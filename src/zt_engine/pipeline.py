"""End-to-end MVP pipeline: prepare -> fit -> calibrate on val -> evaluate (CLI, demo and tests)."""

from __future__ import annotations

import gc
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from zt_engine.data.splits import (
    CONTEXT_OUTPUT_COLUMNS,
    DatasetSplits,
    apply_causal_context_spedia,
    apply_train_fitted_context,
    fit_train_only_artifacts,
    make_strict_temporal_split,
    select_unseen_users,
)
from zt_engine.engine.fusion import (
    DEFAULT_CORROBORATED_CHANNELS,
    DEFAULT_CORROBORATION_P_THRESHOLD,
    DEFAULT_TAIL_POOL_CORROB_SCALE,
    DEFAULT_TAIL_POOL_ETA_MIN,
    DEFAULT_TAIL_POOL_Q,
    DEFAULT_TAIL_POOL_TAU0,
    DEFAULT_WEIGHTS,
    EXTENDED_MODEL_ORDER,
    MODEL_ORDER,
    PROBABILITY_FLOOR,
    TailRiskFusion,
    _mean_fuse,
    fuse_frame_scores,
)
from zt_engine.engine.gates import (
    ALL_HARD_GATES,
    GATE_CRITICAL_DEVICE,
    GATE_DESCRIPTIONS,
    GATE_EXTREME_USB_SURGE,
    NO_GATE,
    compute_hard_gates,
    gate_rank_tier,
)
from zt_engine.engine.mock_pep import DecisionAction
from zt_engine.engine.policy_sazt import SAZTPolicyEngine
from zt_engine.engine.session_risk import SessionRiskAccumulator
from zt_engine.etl.cert_adapter import strip_canary_metadata
from zt_engine.eval.metrics import (
    calibrate_threshold,
    compute_industrial_false_block_rates,
    compute_low_fpr_metrics,
    compute_pre_exfil_lead_time,
    operating_point_metrics,
    peak_memory_mb,
    process_memory_mb,
    to_jsonable,
)
from zt_engine.eval.statistics import test_score_frame, write_test_scores
from zt_engine.models.base import FrameScores, RowMaskView, insider_identity, labeled_benign_mask, normal_event_mask, set_purge_train_malicious
from zt_engine.models.m1_identity import IdentityTrustModel
from zt_engine.models.m2_device import DeviceTrustModel
from zt_engine.models.m3_behavior import M3TrainData, BehaviorTrustModel
from zt_engine.models.m4_permission import PermissionMatchModel
from zt_engine.models.m5_context import (
    DEFAULT_USER_SHIFT_PRIOR,
    IF_MAX_SAMPLES_PER_TREE,
    IF_TAIL_SLOPE,
    IF_TAIL_START,
    ContextTrustModel,
)
from zt_engine.models.m6_joint import DEFAULT_MAX_SAMPLES as M6_DEFAULT_MAX_SAMPLES
from zt_engine.models.m6_joint import (
    DEFAULT_PROJ_GROUPS,
    DEFAULT_RAW_TREES,
    DEFAULT_TREES_PER_PROJ,
    STATE_GRID,
    JointIsolationModel,
)
from zt_engine.schema import CERT_SCENARIOS

# The five first-order channels (kept for every five-channel caller) ...
TRUST_COLUMNS = tuple(f"trust_{m.split('_')[0]}" for m in MODEL_ORDER)
CONF_COLUMNS = tuple(f"conf_{m.split('_')[0]}" for m in MODEL_ORDER)
# ... and the six-channel layout (the second-order joint channel is always scored after M3).
EXTENDED_TRUST_COLUMNS = tuple(f"trust_{m.split('_')[0]}" for m in EXTENDED_MODEL_ORDER)
EXTENDED_CONF_COLUMNS = tuple(f"conf_{m.split('_')[0]}" for m in EXTENDED_MODEL_ORDER)
BLOCKING = frozenset({DecisionAction.BLOCK})
CONTEXT_COLUMNS = CONTEXT_OUTPUT_COLUMNS  # columns produced by the causal context stage


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


FUSE_ROWS = 1_000_000  # rows per block of the per-row fusion laws (bounds their temporaries on the full stream)
MEMORY_TIMELINE: list[dict[str, Any]] = []  # stage-boundary probes of the last `run_mvp` call

# Knobs that are consumed only once the channels are fitted: movable without a refit (`TrustPipeline.recalibrate`).
EVAL_TIME_GROUPS: tuple[str, ...] = ("fusion", "session_risk", "hard_gates", "calibration", "policy")
EVAL_TIME_LEAVES: frozenset[tuple[str, ...]] = frozenset({("models", "m6_joint", "weight"), ("models", "m6_joint", "corroboration_p")})
BOOKKEEPING_GROUPS: tuple[str, ...] = ("outputs", "raw_data", "processed_data", "evaluation", "zero_shot")
BOOKKEEPING_LEAVES: frozenset[tuple[str, ...]] = frozenset({("project", "name"), ("project", "device")})
_POST_FIT_GROUPS: frozenset[str] = frozenset(EVAL_TIME_GROUPS + BOOKKEEPING_GROUPS)
_MISSING = object()


def _leaves(value: Any, prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    """`(path, value)` of every leaf of a nested config (a list is one leaf)."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, (*prefix, str(key)))
    else:
        yield prefix, value


def changed_leaves(before: dict[str, Any], after: dict[str, Any]) -> list[tuple[str, ...]]:
    """Paths of the config leaves whose value differs between two nested configs (added or removed ones included)."""
    old, new = (dict(_leaves(config)) for config in (before, after))
    return sorted(path for path in set(old) | set(new) if old.get(path, _MISSING) != new.get(path, _MISSING))


def is_evaluation_time(path: tuple[str, ...]) -> bool:
    """Whether a config leaf is consumed only after the channels are fitted (so movable without a refit)."""
    return path in EVAL_TIME_LEAVES or path in BOOKKEEPING_LEAVES or (len(path) > 1 and path[0] in _POST_FIT_GROUPS)


def _by_rows(function, *arrays: np.ndarray, rows: int = FUSE_ROWS) -> np.ndarray:
    """Apply a per-row law block by block: identical values, temporaries bounded by `rows`."""
    n = len(arrays[0])
    if n <= rows:
        return function(*arrays)
    return np.concatenate([function(*(a[start : start + rows] for a in arrays)) for start in range(0, n, rows)])


def memory_probe(stage: str) -> dict[str, Any]:
    """Resident / peak process memory at a stage boundary (printed, and kept for the metrics JSON)."""
    rss, peak = process_memory_mb()
    MEMORY_TIMELINE.append({"stage": stage, "rss_mb": rss, "peak_mb": peak})
    print(f"[mem] {stage}: rss={rss:,.0f} MB | peak={peak:,.0f} MB", flush=True)
    return MEMORY_TIMELINE[-1]


def period_mask(timestamps: pd.Series, bounds: list[str]) -> np.ndarray:
    start, end = (pd.Timestamp(v) for v in bounds)
    return ((timestamps >= start) & (timestamps < end + pd.Timedelta(days=1))).to_numpy()


@dataclass
class PreparedData:
    """Context-injected CERT frame plus its strict temporal / cold-start partitions."""

    ctx: pd.DataFrame
    splits: DatasetSplits
    artifacts: dict[str, Any]
    loss_mask: np.ndarray
    dropped_after_test_window: int = 0


def held_out_users(df: pd.DataFrame, config: dict[str, Any]) -> frozenset[str]:
    """The cold-start holdout of a config: role-stratified, seeded, never label-aware. The one
    `prepare_cert` holds out, so the adversarial suite can name the insiders whose account is seen."""
    split_cfg = config["split"]
    test_end = pd.Timestamp(split_cfg["test"][1]) + pd.Timedelta(days=1)
    frame = df[df["timestamp"] < test_end]
    roles = frame.groupby("subject_id", observed=True)["subject_role_tier"].first()
    return select_unseen_users(roles, ratio=float(split_cfg.get("unseen_user_ratio", 0.10)), seed=int(config["project"].get("seed", 42)))


def prepare_cert(df: pd.DataFrame, config: dict[str, Any], *, topology_source: pd.DataFrame | None = None) -> PreparedData:
    """Strict split, train-only `dedicated_owner_pc` fit, then causal context injection.

    `topology_source` is the full CERT stream when `df` is only a user subset. Both the owner table
    and the causal host / session states need the *whole* population: in a user subset the events
    of everybody else are missing, so a host's real owner would be invisible. Either way only
    train-period events of seen (non-held-out) users are used for fitting, and the causal states
    only ever look at an event's own past.
    """
    split_cfg = config["split"]
    seed = int(config["project"].get("seed", 42))
    use_canary_metadata = bool(
        config.get("context", {}).get(
            "use_canary_metadata", config.get("raw_data", {}).get("use_canary_metadata", True)
        )
    )
    set_purge_train_malicious(bool(config.get("training", {}).get("purge_train_malicious", False)))
    test_end = pd.Timestamp(split_cfg["test"][1]) + pd.Timedelta(days=1)
    dropped = int((df["timestamp"] >= test_end).sum())
    if dropped:  # keep the caller's frame when nothing is cut: no copy of the largest frame of the run
        df = df[df["timestamp"] < test_end]
    df = df.reset_index(drop=True)
    if not use_canary_metadata:
        df = strip_canary_metadata(df)
    full = df if topology_source is None else topology_source[topology_source["timestamp"] < test_end].reset_index(drop=True)

    unseen = held_out_users(df, config)
    seen = ~full["subject_id"].isin(unseen).to_numpy()
    train_full = full[period_mask(full["timestamp"], split_cfg["train"]) & seen]
    train_full.attrs["split"] = "train"  # a private slice: the artifact fitters use it in place
    artifacts = fit_train_only_artifacts(
        train_full, owner_threshold=float(config.get("models", {}).get("dedicated_owner_threshold", 0.60))
    )
    artifacts["fit_scope"] = "subset_train" if topology_source is None else "full_train_stream"
    artifacts["fit_users"] = int(train_full["subject_id"].nunique())
    artifacts["fit_rows"] = int(len(train_full))
    artifacts["use_canary_metadata"] = use_canary_metadata
    del train_full
    memory_probe("prepare: train-only artifacts fitted")

    # Causal context over the complete stream, then sliced down to the evaluated users.
    full_ctx = apply_train_fitted_context(full, artifacts["owner_pc_map"], baseline_stats=artifacts)
    memory_probe("prepare: causal context injected")
    if topology_source is None:
        ctx = full_ctx  # already chronological with a fresh RangeIndex: no second sort, no copy
    else:
        if "event_seq" not in df or "event_seq" not in full_ctx:
            raise KeyError("both Parquets need `event_seq`; re-run scripts/run_etl.py")
        context_cols = [
            c for c in full_ctx.columns
            if c in set(CONTEXT_COLUMNS) | {"is_own_host", "cross_domain_flag"}
        ]
        ctx = df.drop(columns=context_cols, errors="ignore").merge(
            full_ctx[context_cols + ["event_seq"]], on="event_seq", how="left", validate="one_to_one"
        )
        ctx = ctx.sort_values("timestamp", kind="stable").reset_index(drop=True)
    del full, full_ctx
    assert ctx["host_class"].notna().to_numpy().all() and ctx["is_own_host"].notna().to_numpy().all()
    splits = make_strict_temporal_split(ctx, split_cfg, seed=seed)
    assert set(splits.unseen_users) == set(unseen)
    loss_mask = np.zeros(len(ctx), dtype=bool)
    loss_mask[splits.train.index.to_numpy()] = normal_event_mask(splits.train)
    memory_probe("prepare: temporal / cold-start splits")
    return PreparedData(ctx=ctx, splits=splits, artifacts=artifacts, loss_mask=loss_mask, dropped_after_test_window=dropped)


class TrustPipeline:
    """Decoupled trust models + hard gates + fusion + SA-ZT policy, fitted on the train split only.

    Five first-order models (`MODEL_ORDER`) by default since V1.0, plus - when `models.m6_joint` is
    enabled (the default) - the second-order joint channel `m6_joint`, which is scored after M3
    because it reads M3's causal hidden state. Every helper reads `active_models`, so the same code
    serves the five-channel and the six-channel layout.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.seed = int(config["project"].get("seed", 42))
        model_cfg = config.get("models", {})
        m3_cfg, m5_cfg, m6_cfg = model_cfg.get("m3_behavior", {}), model_cfg.get("m5_context", {}), model_cfg.get("m6_joint", {})
        self.m3_enabled = bool(m3_cfg.get("enabled", True))
        self.models: dict[str, Any] = {
            "m1_identity": IdentityTrustModel(),
            "m2_device": DeviceTrustModel(),
            "m4_permission": PermissionMatchModel(),
            "m5_context": ContextTrustModel(
                seed=self.seed,
                max_samples=int(m5_cfg.get("max_samples", IF_MAX_SAMPLES_PER_TREE)),
                user_shift_prior=float(m5_cfg.get("user_shift_prior", DEFAULT_USER_SHIFT_PRIOR)),
                tail_start=float(m5_cfg.get("tail_start", IF_TAIL_START)),
                tail_slope=float(m5_cfg.get("tail_slope", IF_TAIL_SLOPE)),
            ),
        }
        if self.m3_enabled:
            self.models["m3_behavior"] = BehaviorTrustModel(
                causal_only=bool(m3_cfg.get("causal_only", True)),
                allow_cheat_words=bool(m3_cfg.get("allow_cheat_words", False)),
                window_size=int(m3_cfg.get("window_size", 50)),
                hidden_dim=int(m3_cfg.get("hidden_dim", 32)),
                device=str(config["project"].get("device", "auto")),
                bayesian_shrinkage=m3_cfg.get("bayesian_shrinkage"),
                backbone=str(m3_cfg.get("backbone", "dual_gcn_gru")),
            )
        # Second-order joint channel: off (`enabled: false`) restores the five-channel system.
        self.m6_enabled = bool(m6_cfg.get("enabled", True))
        if self.m6_enabled:
            self.models["m6_joint"] = JointIsolationModel(
                seed=self.seed,
                use_random_proj=bool(m6_cfg.get("use_random_proj", False)),
                n_raw_trees=int(m6_cfg.get("n_raw_trees", DEFAULT_RAW_TREES)),
                n_proj_groups=int(m6_cfg.get("n_proj_groups", DEFAULT_PROJ_GROUPS)),
                trees_per_proj=int(m6_cfg.get("trees_per_proj", DEFAULT_TREES_PER_PROJ)),
                max_samples=int(m6_cfg.get("max_samples", M6_DEFAULT_MAX_SAMPLES)),
                state_grid=float(m6_cfg.get("state_grid", STATE_GRID)),
            )
        base_models = tuple(m for m in MODEL_ORDER if m != "m3_behavior" or self.m3_enabled)
        self.active_models: tuple[str, ...] = base_models + (("m6_joint",) if self.m6_enabled else ())
        self.trust_columns = tuple(f"trust_{m.split('_')[0]}" for m in self.active_models)
        self.conf_columns = tuple(f"conf_{m.split('_')[0]}" for m in self.active_models)
        training = config.get("training", {})
        self.purge_train_malicious = set_purge_train_malicious(training.get("purge_train_malicious", False))
        policy_cfg = config.get("policy", {})
        self.own_host_readonly_step_up = bool(policy_cfg.get("own_host_readonly_step_up", True))
        self.inactive_offhours_usb_no_step_up = bool(policy_cfg.get("inactive_offhours_usb_no_step_up", True))
        self.policy = SAZTPolicyEngine(
            own_host_readonly_step_up=self.own_host_readonly_step_up,
            inactive_offhours_usb_no_step_up=self.inactive_offhours_usb_no_step_up,
        )
        self.enabled_gates: tuple[str, ...] = ALL_HARD_GATES
        self.disabled_gates: dict[str, float] = {}
        self.gate_val_rates: dict[str, float] = {}
        self.thresholds: dict[str, float] = {}
        fusion_cfg = config.get("fusion", {})
        fusion_weights = {**DEFAULT_WEIGHTS, **{str(k): float(v) for k, v in (fusion_cfg.get("weights") or {}).items()}}
        if self.m6_enabled and "m6_joint" not in (fusion_cfg.get("weights") or {}):
            fusion_weights["m6_joint"] = float(m6_cfg.get("weight", DEFAULT_WEIGHTS["m6_joint"]))
        self._fusion_kwargs: dict[str, Any] = {
            "tail_mass": float(fusion_cfg.get("tail_mass", 0.01)),
            "salience_beta": float(fusion_cfg.get("salience_beta", 0.5)),
            "fixed_mode": fusion_cfg.get("mode"),
            "seed": self.seed,
            "names": self.active_models,
            "weights": fusion_weights,
            "corroborated_channels": tuple(fusion_cfg.get("corroborated_channels", DEFAULT_CORROBORATED_CHANNELS)),
            "corroboration_p_threshold": float(
                fusion_cfg.get("corroboration_p", m6_cfg.get("corroboration_p", DEFAULT_CORROBORATION_P_THRESHOLD))
            ),
            "tail_pool_tau0": float(fusion_cfg.get("tail_pool_tau0", DEFAULT_TAIL_POOL_TAU0)),
            "tail_pool_q": float(fusion_cfg.get("tail_pool_q", DEFAULT_TAIL_POOL_Q)),
            "tail_pool_eta_min": float(fusion_cfg.get("tail_pool_eta_min", DEFAULT_TAIL_POOL_ETA_MIN)),
            "tail_pool_corrob_scale": float(fusion_cfg.get("tail_pool_corrob_scale", DEFAULT_TAIL_POOL_CORROB_SCALE)),
            "tail_pool_pmin": float(fusion_cfg.get("tail_pool_pmin", PROBABILITY_FLOOR)),
        }
        self.fusion = TailRiskFusion(**self._fusion_kwargs)
        sess_cfg = config.get("session_risk", {})
        self.session_risk = SessionRiskAccumulator(
            enabled=bool(sess_cfg.get("enabled", True)),
            half_life_sec=float(sess_cfg.get("half_life_sec", 1800.0)),
            carry_weight=float(sess_cfg.get("carry_weight", 0.50)),
            reset_gap_sec=float(sess_cfg.get("reset_gap_sec", 14400.0)),
            mild_fpr=float(sess_cfg.get("mild_fpr", 0.05)),
            logoff_residual=bool(sess_cfg.get("logoff_residual_carry", True)),
        )
        self._ctx_scored: pd.DataFrame | None = None
        self._ctx_frame: pd.DataFrame | None = None  # the scored stream (independent of M3.fit)
        self.fit_seconds: float = 0.0
        self.batch_scoring_seconds: float = 0.0
        self.batch_scoring_events: int = 0

    # ------------------------------------------------------------------ fit
    def fit(self, prepared: PreparedData) -> TrustPipeline:
        started = time.perf_counter()
        train = prepared.splits.train
        for name in ("m1_identity", "m2_device", "m4_permission", "m5_context"):
            self.models[name].fit(train)
        memory_probe("fit: M1 / M2 / M4 / M5 fitted")
        m3_cfg = self.config.get("models", {}).get("m3_behavior", {})
        # Strictly the train partition: with the non-causal ablation switch a window spanning the
        # 10/31-11/01 boundary would otherwise pull validation steps into the training loss.
        train = prepared.splits.train  # read positionally by M3 / M6: no copy of the partition
        m3 = self.models.get("m3_behavior")
        if self.m3_enabled and m3 is not None:
            m3.fit(
                M3TrainData(
                    df=train,
                    loss_mask=prepared.loss_mask[prepared.splits.train.index.to_numpy()] if self.purge_train_malicious
                    else np.ones(len(train), dtype=bool),
                ),
                epochs=int(m3_cfg.get("epochs", 5)),
                batch_size=int(m3_cfg.get("batch_size", 128)),
                lr=float(m3_cfg.get("lr", 1e-3)),
                seed=self.seed,
                steps_per_epoch=int(m3_cfg.get("steps_per_epoch", 60)),
                samples_per_epoch=m3_cfg.get("samples_per_epoch"),
            )
        if self.m6_enabled:
            # The joint channel learns from M3's strictly causal train states (or pure tabular when M3 is disabled).
            train_states = m3.score_frame(train).extras["state_vec"] if (self.m3_enabled and m3 is not None) else None
            self.models["m6_joint"].fit(train, state_vec=train_states)
            del train_states
        memory_probe("fit: M1-M5 + M3 + M6 fitted on train")
        self._ctx_frame, self._ctx_scored = prepared.ctx, None
        val_scored = self.score_trust(prepared.splits.val, reuse_ctx=True)
        memory_probe("fit: full stream scored")
        self._calibrate(val_scored)
        # Release cached training frame/arrays once fit + reference calibration have completed.
        if m3 is not None:
            m3._fitted_frame = None
            m3._fitted_cache = None
        gc.collect()
        memory_probe("fit: calibrated, M3 train cache released")
        self.fit_seconds = time.perf_counter() - started
        return self

    def _calibrate(self, val_scored: pd.DataFrame) -> None:
        """Validation-only: switch off gates with benign cost, then set policy thresholds."""
        calib = self.config.get("calibration", {})
        target_fpr = float(calib.get("target_val_fpr", 0.01))
        max_gate_rate = float(self.config.get("hard_gates", {}).get("max_benign_val_rate", 5e-4))
        benign = labeled_benign_mask(val_scored)
        val = val_scored.reset_index(drop=True)
        enabled = []
        for gate in ALL_HARD_GATES:
            mask = compute_hard_gates(val, self._frame_scores(val), enabled=(gate,)).mask
            rate = float((mask & benign).sum() / max(benign.sum(), 1))
            self.gate_val_rates[gate] = rate
            if rate <= max_gate_rate:
                enabled.append(gate)
            else:
                self.disabled_gates[gate] = rate
        self.enabled_gates = tuple(enabled)
        # Fusion law: calibrated on the benign validation tails; the labels only decide between
        # the product law and the non-negative log-odds law (never more than one weight per model).
        self.fusion = TailRiskFusion(**self._fusion_kwargs).fit(
            self._model_matrix(val, self.trust_columns), self._model_matrix(val, self.conf_columns), benign,
            val["eval_is_malicious_event"].to_numpy(dtype=bool),  # same positives as the evaluation
        )
        # U2: calibrate mild excess threshold strictly on benign validation ungated risks (unsupervised).
        ungated_val = self._fuse_law(self._model_matrix(val, self.trust_columns), self._model_matrix(val, self.conf_columns))
        self.session_risk.fit((1.0 - ungated_val)[benign])
        # The stream was scored before the fusion & session laws existed: re-fuse it causally.
        if self._ctx_scored is not None:
            self._ctx_scored = self._refuse(self._ctx_scored)
            val_post = self._ctx_scored.loc[val_scored.index]
            risk = val_post["risk"].to_numpy(dtype=np.float64)
        else:
            val_post = self._refuse(val.copy())
            risk = val_post["risk"].to_numpy(dtype=np.float64)
        self.fusion_report = {
            "mode": self.fusion.mode,
            "tail_mass": self.fusion.tail_mass,
            "val_recall_at_fpr_1pct": self.fusion.comparison.get(self.fusion.mode, {}).get("recall_at_fpr_0.01"),
            "session_risk_enabled": self.session_risk.enabled,
            "session_risk_tau_mild": self.session_risk.tau_mild,
        }
        benign_risk = risk[benign]
        self.thresholds = {
            "block": calibrate_threshold(benign_risk, target_fpr),
            "step_up": calibrate_threshold(benign_risk, float(calib.get("step_up_fpr", 0.05))),
            "mask": calibrate_threshold(benign_risk, float(calib.get("mask_fpr", 0.10))),
        }
        # Policy acts on trust = 1 - risk.
        self.policy = SAZTPolicyEngine(
            block_trust=1.0 - self.thresholds["block"],
            step_up_trust=1.0 - self.thresholds["step_up"],
            mask_trust=1.0 - self.thresholds["mask"],
            own_host_readonly_step_up=self.own_host_readonly_step_up,
            inactive_offhours_usb_no_step_up=self.inactive_offhours_usb_no_step_up,
        )

    # ------------------------------------------------------------------ sensitivity
    def recalibrate(self, config: dict[str, Any], prepared: PreparedData, *, scored: pd.DataFrame | None = None) -> TrustPipeline:
        """This pipeline's fitted channels under the evaluation-time knobs of another config.

        Only what is consumed once the channels are fitted may differ - the fusion law (`fusion.*`
        and the joint channel's `weight` / `corroboration_p`), the U2 session accumulator
        (`session_risk.*`), the gate budget, the policy thresholds and the SA-ZT flags. Anything
        `fit` trains with (under `models`, the split, the seed) must be unchanged, and the call
        refuses it otherwise. The result is a fresh pipeline built from `config` with this one's
        fitted models, run through the same validation-only calibration `fit` ends with, so its
        evaluation is comparable with the reference run. `scored` is an already channel-scored
        context frame of the same stream (a previous result's `_score_context()`), reused instead
        of scoring the stream again.
        """
        foreign = [".".join(path) for path in changed_leaves(self.config, config) if not is_evaluation_time(path)]
        if foreign:
            raise ValueError(f"consumed while fitting, so not changeable after the fact: {foreign}")
        pipe = TrustPipeline(config)
        pipe.models, pipe.fit_seconds = self.models, self.fit_seconds
        if scored is None:
            pipe._ctx_frame = prepared.ctx  # scored in place on first use, exactly as in `fit`
        else:
            if len(scored) != len(prepared.ctx):
                raise ValueError(f"the scored stream has {len(scored)} rows, the prepared one {len(prepared.ctx)}")
            pipe._ctx_scored = scored
        pipe._calibrate(pipe.score_trust(prepared.splits.val, reuse_ctx=True))
        return pipe
    @staticmethod
    def _frame_scores(scored: pd.DataFrame) -> dict[str, Any]:
        from zt_engine.models.base import FrameScores

        out = {}
        for name, col in zip(MODEL_ORDER, TRUST_COLUMNS):
            if col not in scored:
                continue
            extras: dict[str, Any] = {}
            if name == "m3_behavior" and "m3_nll_ratio" in scored:
                extras["nll_ratio"] = scored["m3_nll_ratio"].to_numpy()
            elif name == "m2_device" and "gate_m2_usb_surge" in scored:
                extras["extreme_usb_surge"] = scored["gate_m2_usb_surge"].to_numpy(dtype=bool)
            out[name] = FrameScores(
                trust=scored[col].to_numpy(),
                confidence=scored[f"conf_{col[6:]}"].to_numpy(),
                hard_gate=scored[f"gate_{col[6:]}"].to_numpy(dtype=bool),
                extras=extras,
            )
        # The second-order channel is present only in a six-channel scored frame.
        if "trust_m6" in scored:
            out["m6_joint"] = FrameScores(
                trust=scored["trust_m6"].to_numpy(),
                confidence=scored["conf_m6"].to_numpy(),
                hard_gate=scored["gate_m6"].to_numpy(dtype=bool),
            )
        return out

    def _score_context(self) -> pd.DataFrame:
        """The cached context frame with every channel's score, scored in place on first use."""
        if self._ctx_scored is None:
            started = time.perf_counter()
            # In place: a second copy of the largest frame of the run (the whole stream) would only
            # mirror the one the caller already holds.
            self._ctx_scored = self._score(self._ctx_frame, in_place=True)
            self.batch_scoring_seconds = time.perf_counter() - started
            self.batch_scoring_events = len(self._ctx_scored)
        return self._ctx_scored

    def score_trust(self, df: pd.DataFrame, *, reuse_ctx: bool = False) -> pd.DataFrame:
        """Per-model `<S_m, C_m>`, hard gates and fused trust for every row of `df`."""
        if reuse_ctx:
            return self._score_context().loc[df.index].copy()
        return self._score(df.reset_index(drop=True))

    def test_view(self, index: pd.Index, *, guard: bool | None = None) -> RowMaskView:
        """The rows at `index` (positions of the context frame) of the scored stream, with policy
        decisions, as a column view: the input of the test-split evaluation, without copying the rows."""
        full = self._score_context()
        positions = np.asarray(index)
        rows = np.zeros(len(full), dtype=bool)
        rows[positions] = True
        decisions = pd.Series(self.decide(RowMaskView(full, rows), guard=guard), index=positions)
        return RowMaskView(full, rows, extra={"decision": decisions})

    def _score(self, df: pd.DataFrame, *, in_place: bool = False) -> pd.DataFrame:
        scored = df if in_place else df.copy()
        frame_scores: dict[str, Any] = {}
        for name in self.active_models:
            short = name.split("_")[0]
            if name == "m6_joint":
                # Second-order channel: reads M3's strictly causal state of these very rows (or None if M3 is off).
                m3_state = frame_scores["m3_behavior"].extras["state_vec"] if "m3_behavior" in frame_scores else None
                scores = self.models[name].score_frame(df, {"state_vec": m3_state})
            else:
                scores = self.models[name].score_frame(df)
            frame_scores[name] = scores
            scored[f"trust_{short}"] = scores.trust
            scored[f"conf_{short}"] = scores.confidence
            scored[f"gate_{short}"] = scores.hard_gate
            if name == "m3_behavior":
                scored["m3_nll_ratio"] = scores.extras["nll_ratio"]
            elif name == "m2_device" and "extreme_usb_surge" in scores.extras:
                scored["gate_m2_usb_surge"] = scores.extras["extreme_usb_surge"]
        # RAM hygiene: the `(n, hidden_dim)` causal state vectors were only needed to score M6.
        for scores in frame_scores.values():
            scores.extras.pop("state_vec", None)
        return self._refuse(scored, frame_scores)

    def _refuse(self, scored: pd.DataFrame, frame_scores: dict[str, Any] | None = None) -> pd.DataFrame:
        """(Re)apply hard gates + fusion + causal U2 session risk on a scored frame."""
        frame_scores = frame_scores if frame_scores is not None else self._frame_scores(scored)
        gates = compute_hard_gates(scored, frame_scores, enabled=self.enabled_gates)
        trust = self._model_matrix(scored, self.trust_columns)
        confidence = self._model_matrix(scored, self.conf_columns)
        ungated = self._fuse_law(trust, confidence)
        session_trust = self.session_risk.apply_frame(scored, ungated, gates.mask)
        scored["hard_gated"] = gates.mask
        scored["gate_reason"] = gates.reason
        scored["uncertainty"] = self._uncertainty(trust, confidence)
        scored["trust_ungated"] = ungated
        scored["trust_session"] = session_trust
        scored["trust_fused"] = np.where(gates.mask, 0.0, session_trust)
        scored["risk"] = 1.0 - scored["trust_fused"]
        # Two-tier unsupervised ranking score for low-FPR curves (policy decisions are unchanged):
        # structural zero-FPR policy violations sort in tier 2 ([2, 3]), statistical surge gates
        # sort in tier 1 ([1, 2]), and ungated session-accumulated risks sort in tier 0 ([0, 1]).
        base_rank = 1.0 - session_trust
        tier = gate_rank_tier(gates.reason, getattr(self, "gate_val_rates", None))
        scored["risk_rank"] = tier + base_rank
        return scored

    @staticmethod
    def _model_matrix(scored: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
        return np.column_stack([scored[col].to_numpy(dtype=np.float64) for col in columns])

    def _fuse_law(self, trust: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        """Fused trust before hard gates: the calibrated tail law, or the plain mean if unfitted."""
        if self.fusion.is_fitted:
            return _by_rows(self.fusion.fuse, trust, confidence)

        def plain(t: np.ndarray, c: np.ndarray) -> np.ndarray:
            zeros = np.zeros(len(t), dtype=bool)
            return fuse_frame_scores({name: FrameScores(t[:, i], c[:, i], zeros) for i, name in enumerate(self.active_models)})["trust_fused"]

        return _by_rows(plain, trust, confidence)

    def _uncertainty(self, trust: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        """The reference law's epistemic uncertainty (`fuse_frame_scores`), law applied block by block."""
        weights = np.array([DEFAULT_WEIGHTS[name] for name in self.active_models], dtype=np.float64)
        return _by_rows(lambda t, c: _mean_fuse(t, c, weights)[1], trust, confidence)

    def _fuse_trust(self, scored: pd.DataFrame, gate_mask: np.ndarray) -> np.ndarray:
        return np.where(gate_mask, 0.0, self._fuse_law(self._model_matrix(scored, self.trust_columns), self._model_matrix(scored, self.conf_columns)))

    def decide(self, scored: pd.DataFrame, *, guard: bool | None = None) -> np.ndarray:
        """Policy decisions; `guard=False` evaluates the pure-threshold policy (SA-ZT guard off)."""
        saved = self.policy.own_host_readonly_step_up
        self.policy.own_host_readonly_step_up = saved if guard is None else guard
        try:
            return self.policy.evaluate_frame(scored, scored["trust_fused"].to_numpy(), scored["hard_gated"].to_numpy())
        finally:
            self.policy.own_host_readonly_step_up = saved

    def score(self, df: pd.DataFrame, *, reuse_ctx: bool = False) -> pd.DataFrame:
        scored = self.score_trust(df, reuse_ctx=reuse_ctx)
        scored["decision"] = self.decide(scored)
        return scored

    def score_spedia(self, spedia_df: pd.DataFrame) -> pd.DataFrame:
        """Zero-shot: CERT-trained models applied to SPEDIA with label-free causal context."""
        return self.score(apply_causal_context_spedia(spedia_df))

    def m3_feature_columns(self) -> list[str]:
        from zt_engine.schema import M3_FEATURE_COLUMNS

        return list(M3_FEATURE_COLUMNS)

    def fusion_input_columns(self) -> list[str]:
        from zt_engine.schema import SUPPORT_MODEL_INPUT_COLUMNS

        return list(SUPPORT_MODEL_INPUT_COLUMNS)

    # ------------------------------------------------------------------ single request path
    def evaluate_event(
        self,
        event_row: pd.DataFrame,
        history: pd.DataFrame | None = None,
        *,
        engine_timeout: bool = False,
    ) -> dict[str, Any]:
        """One request: every `ModelScore` -> hard gates -> fusion -> SA-ZT action.

        `history` holds the subject's earlier events (already context-injected) so M3 scores the
        request causally from its own past only; the joint channel then reads that causal state.
        """
        from zt_engine.engine.fusion import fuse_model_scores
        from zt_engine.models.base import ModelScore

        row = event_row.reset_index(drop=True)
        frame_scores = {
            name: self.models[name].score_frame(row) for name in self.active_models if name not in ("m3_behavior", "m6_joint")
        }
        if self.m3_enabled and "m3_behavior" in self.models:
            frame_scores["m3_behavior"] = self.models["m3_behavior"].score_frame(row, {"history": history})
        if self.m6_enabled:
            m3_state = frame_scores["m3_behavior"].extras["state_vec"] if "m3_behavior" in frame_scores else None
            frame_scores["m6_joint"] = self.models["m6_joint"].score_frame(row, {"state_vec": m3_state})
        gates = compute_hard_gates(row, frame_scores, enabled=self.enabled_gates)
        gate_flags = {name: bool(frame_scores[name].hard_gate[0]) for name in self.active_models}
        fused_result = fuse_model_scores(
            {name: ModelScore(float(frame_scores[name].trust[0]), float(frame_scores[name].confidence[0]),
                              list(frame_scores[name].reasons[0]), name) for name in self.active_models},
            hard_gate_flags=gate_flags,
            fusion=self.fusion,
        )
        if gates.mask[0]:
            fused_result = fused_result.__class__(0.0, 0.0, True, str(gates.reason[0]), fused_result.model_trust)
        event = {col: (row[col].iloc[0].item() if hasattr(row[col].iloc[0], "item") else row[col].iloc[0]) for col in row.columns}
        action = self.policy.evaluate(fused_result, event, engine_timeout=engine_timeout)
        return {
            "model_scores": {name: (float(frame_scores[name].trust[0]), float(frame_scores[name].confidence[0]), list(frame_scores[name].reasons[0])) for name in self.active_models},
            "fused": fused_result,
            "action": action,
            "event": event,
        }

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Persist fitted models and thresholds (the bulky event frames are not saved)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cache, self._ctx_scored = self._ctx_scored, None
        ctx_frame, self._ctx_frame = self._ctx_frame, None
        m3 = self.models.get("m3_behavior")
        # M3's fitted-frame cache (per-event NLL / state vectors) is rebuilt on demand, never stored.
        fitted_frame = m3._fitted_frame if m3 is not None else None
        fitted_cache = m3._fitted_cache if m3 is not None else None
        if m3 is not None:
            m3._fitted_frame = None
            m3._fitted_cache = None
        try:
            torch.save(self, Path(path))
        finally:
            self._ctx_scored, self._ctx_frame = cache, ctx_frame
            if m3 is not None:
                m3._fitted_frame, m3._fitted_cache = fitted_frame, fitted_cache

    @classmethod
    def load(cls, path: str | Path) -> TrustPipeline:
        map_location = None if torch.cuda.is_available() else torch.device("cpu")
        pipe = torch.load(Path(path), map_location=map_location, weights_only=False)
        pipe._ctx_scored = None
        pipe._ctx_frame = None
        m3 = pipe.models.get("m3_behavior")
        if m3 is not None:
            m3._fitted_cache = None
        if not hasattr(pipe, "m3_enabled"):
            pipe.m3_enabled = "m3_behavior" in pipe.models
        if not hasattr(pipe, "active_models"):  # a checkpoint from before the joint channel existed
            pipe.m6_enabled, pipe.active_models = False, MODEL_ORDER
            pipe.trust_columns, pipe.conf_columns = TRUST_COLUMNS, CONF_COLUMNS
            pipe.inactive_offhours_usb_no_step_up = False
            pipe._fusion_kwargs = {
                "tail_mass": pipe.fusion.tail_mass, "salience_beta": pipe.fusion.salience_beta, "fixed_mode": pipe.fusion.fixed_mode,
                "seed": pipe.seed, "names": MODEL_ORDER, "corroborated_channels": (), "corroboration_p_threshold": pipe.fusion.corroboration_p_threshold,
            }
        if m3 is not None and m3.net is not None:
            m3.device = next(m3.net.parameters()).device
        return pipe

    def attach(self, prepared: PreparedData) -> TrustPipeline:
        """Point a loaded pipeline at a freshly prepared stream: the next evaluation scores that stream in place.

        The fitted models and thresholds are untouched - this is how a stream that differs from the
        fitted one at test time only (an evasion condition) is scored by the very same model.
        """
        self._ctx_frame, self._ctx_scored = prepared.ctx, None
        return self


def evaluate_split(scored: pd.DataFrame, thresholds: dict[str, float], *, rows: np.ndarray | None = None) -> dict[str, Any]:
    """Low-FPR metrics (risk score) + operational metrics at the val-calibrated block threshold.

    `rows` (a boolean mask over `scored`) restricts the evaluation to a user slice without copying it."""
    pick = (lambda column: column.to_numpy()) if rows is None else (lambda column: column.to_numpy()[rows])
    blocked = pick(scored["decision"].isin(BLOCKING))
    if "risk_rank" not in scored:
        raise KeyError("risk_rank missing: score the frame with TrustPipeline.score()")
    risk = pick(scored["risk_rank"])
    labels = {
        "malicious_event": pick(scored["eval_is_malicious_event"]).astype(bool),
        "insider_window": pick(scored["eval_is_insider_window"]).astype(bool),
    }
    subjects = pick(scored["subject_id"])
    out: dict[str, Any] = {"events": int(len(risk)), "users": int(pd.Series(subjects).nunique())}
    for name, y in labels.items():
        out[name] = {
            **compute_low_fpr_metrics(y, risk),
            "blocked_at_operating_point": operating_point_metrics(y, blocked.astype(float), 0.5),
        }
    out["benign_block_rate"] = float(blocked[~(labels["malicious_event"] | labels["insider_window"])].mean())
    return out


def evaluate_cert(
    pipe: TrustPipeline, prepared: PreparedData, *, keep_test_scores: bool = False
) -> dict[str, Any] | tuple[dict[str, Any], pd.DataFrame]:
    """Val / test / seen / cold-start evaluation of a fitted pipeline on the prepared CERT data.

    With `keep_test_scores` the scored test events are returned next to the metrics: the fused score
    and every channel's trust per event, all the user-level bootstrap and the DeLong tests need
    (Table A rows included) without scoring the stream a second time."""
    splits, thresholds = prepared.splits, pipe.thresholds
    seen = ~splits.test["subject_id"].isin(splits.unseen_users).to_numpy()
    # Insiders with answer-keyed events in test, split by whether their own account was held out.
    # Recorded per run: with four observable insiders (r6.2) the seed decides who is unseen, and
    # the cold-start numbers must not be read as model variance.
    test_insiders = sorted(set(insider_identity(splits.test)[splits.test["eval_is_malicious_event"].to_numpy(dtype=bool)]))
    unseen_insiders = [user for user in test_insiders if user in splits.unseen_users]
    result: dict[str, Any] = {
        "thresholds": thresholds,
        "hard_gates": {
            "enabled": list(pipe.enabled_gates),
            "disabled_benign_val_rate": pipe.disabled_gates,
            "benign_val_rate": pipe.gate_val_rates,
            "descriptions": {g: GATE_DESCRIPTIONS[g] for g in pipe.enabled_gates},
        },
        "splits": {
            "train": {"events": int(len(splits.train)), "users": int(splits.train["subject_id"].nunique())},
            "val": {"events": int(len(splits.val)), "users": int(splits.val["subject_id"].nunique())},
            "val_positives": int(splits.val["eval_is_malicious_event"].sum()),
            "test": {"events": int(len(splits.test)), "users": int(splits.test["subject_id"].nunique())},
            "unseen_users": len(splits.unseen_users),
            "unseen_insiders": len(unseen_insiders),
            "test_insiders": {"seen": [u for u in test_insiders if u not in unseen_insiders], "unseen": unseen_insiders},
            "dropped_after_test_window": prepared.dropped_after_test_window,
        },
    }
    # The test rows are read through a column view of the scored stream: copying them out of the
    # full frame would hold a quarter of the stream a second time for the whole evaluation.
    test_scored = pipe.test_view(splits.test.index)
    result.update(
        val=evaluate_split(pipe.score(splits.val, reuse_ctx=True), thresholds),
        test=evaluate_split(test_scored, thresholds),
        test_seen_users=evaluate_split(test_scored, thresholds, rows=seen),
        test_unseen_users_cold_start=evaluate_split(test_scored, thresholds, rows=~seen),
    )
    blocked_guarded = test_scored["decision"].isin(BLOCKING).to_numpy()
    result["test_false_block_rates"] = compute_industrial_false_block_rates(test_scored, blocked_guarded)
    result["per_scenario"] = per_scenario_recall(test_scored)
    result["pre_exfiltration_lead_time"] = compute_pre_exfil_lead_time(test_scored, blocked_guarded)
    gated = test_scored["hard_gated"].to_numpy(dtype=bool)
    gate_counts = pd.Series(test_scored["gate_reason"].to_numpy()[gated]).value_counts()
    result["test_gate_fires"] = {str(k): int(v) for k, v in gate_counts.items()}
    result["test_decisions"] = dict(pd.Series(decision_values(test_scored["decision"].to_numpy())).value_counts().items())
    # Guard on / off on the same scores, so both rows are directly comparable: the guard-off view
    # only overlays another decision column, nothing is copied or switched in place.
    unguarded = pipe.test_view(splits.test.index, guard=False)
    blocked_unguarded = unguarded["decision"].isin(BLOCKING).to_numpy()
    result["test_policy_guard_off"] = evaluate_split(unguarded, thresholds)
    result["false_block_rates_guard_off"] = compute_industrial_false_block_rates(unguarded, blocked_unguarded)
    benign_test = labeled_benign_mask(test_scored)
    guarded = blocked_unguarded & ~blocked_guarded
    result["own_host_readonly_guard"] = {
        "rule": "read-only access on the own terminal with no export channel: step-up instead of a "
                "score-driven block (never overrides a hard gate); no asset name is inspected",
        "enabled": pipe.own_host_readonly_step_up,
        "benign_events_downgraded_from_block": int((guarded & benign_test).sum()),
        "malicious_events_downgraded_from_block": int((guarded & ~benign_test).sum()),
    }
    result["ablation_a_cert_test_modules"] = module_ablation(test_scored)
    result["ablation_a_decoy_hit_subset"] = decoy_subset_ablation(test_scored)
    y_test = test_scored["eval_is_malicious_event"].to_numpy(dtype=bool)
    result["ablation_u2_session_risk"] = {
        "enabled": pipe.session_risk.enabled,
        "half_life_sec": pipe.session_risk.half_life_sec,
        "carry_weight": pipe.session_risk.carry_weight,
        "tau_mild": pipe.session_risk.tau_mild,
        "Fusion_noGate": _compact(compute_low_fpr_metrics(y_test, 1.0 - test_scored["trust_ungated"].to_numpy())),
        "Fusion_SessionAcc": _compact(compute_low_fpr_metrics(y_test, 1.0 - test_scored["trust_session"].to_numpy())),
        "Full_System": _compact(compute_low_fpr_metrics(y_test, test_scored["risk_rank"].to_numpy())),
    }
    # Explicit RCAD-ML (pure learning layer, zero hard gates) vs RCAD-Full (+ auto-admitted hard gates).
    target_fpr = float(pipe.config.get("calibration", {}).get("target_val_fpr", 0.01))
    val_scored_full = pipe.score(splits.val, reuse_ctx=True)
    val_ben = labeled_benign_mask(val_scored_full)
    val_ml_risk = 1.0 - val_scored_full["trust_session"].to_numpy(dtype=np.float64)
    thresh_ml = calibrate_threshold(val_ml_risk[val_ben], target_fpr)
    test_ml_risk = 1.0 - test_scored["trust_session"].to_numpy(dtype=np.float64)
    blocked_ml = test_ml_risk >= thresh_ml
    keys_ml = ["eval_scenario_id", "eval_is_malicious_event", "subject_id", "timestamp"]
    if "eval_insider_id" in test_scored:
        keys_ml.append("eval_insider_id")
    scored_ml = pd.DataFrame({k: test_scored[k].to_numpy() for k in keys_ml})
    scored_ml["decision"] = pd.Series(
        [DecisionAction.BLOCK if b else DecisionAction.ALLOW for b in blocked_ml], dtype=object
    )

    def _ml_slice(mask: np.ndarray | None) -> dict[str, Any]:
        y_s = y_test if mask is None else y_test[mask]
        r_s = test_ml_risk if mask is None else test_ml_risk[mask]
        b_s = blocked_ml if mask is None else blocked_ml[mask]
        return {
            **compute_low_fpr_metrics(y_s, r_s),
            "blocked_at_operating_point": operating_point_metrics(y_s, b_s.astype(float), 0.5),
        }

    result["rcad_ml_vs_full"] = {
        "rcad_ml": {
            "threshold_at_val_fpr": float(thresh_ml),
            "test": _ml_slice(None),
            "test_seen_users": _ml_slice(seen),
            "test_unseen_users_cold_start": _ml_slice(~seen),
            "test_false_block_rates": compute_industrial_false_block_rates(test_scored, blocked_ml),
            "per_scenario": per_scenario_recall(scored_ml),
            "pre_exfiltration_lead_time": compute_pre_exfil_lead_time(test_scored, blocked_ml),
        },
        "rcad_full": {
            "threshold_at_val_fpr": float(thresholds["block"]),
            "enabled_gates": list(pipe.enabled_gates),
            "test": result["test"]["malicious_event"],
            "test_seen_users": result["test_seen_users"]["malicious_event"],
            "test_unseen_users_cold_start": result["test_unseen_users_cold_start"]["malicious_event"],
            "test_false_block_rates": result["test_false_block_rates"],
            "per_scenario": result["per_scenario"],
            "pre_exfiltration_lead_time": result["pre_exfiltration_lead_time"],
        },
    }
    # True Day-1 Onboarding Cold-Start slice (zero pre-test M3 state, session, window, or host-claim cache).
    result["test_day1_onboarding_cold_start"] = evaluate_day1_cold_start(pipe, prepared)
    result["fit_seconds"] = pipe.fit_seconds
    result["m3_train_log"] = pipe.models["m3_behavior"].train_log if "m3_behavior" in pipe.models else []
    result["m3_backbone"] = getattr(pipe.models.get("m3_behavior"), "backbone", "disabled")
    result["m3_shrinkage_mode"] = (
        pipe.models["m3_behavior"].shrinkage.get("mode") if "m3_behavior" in pipe.models else "disabled"
    )
    if not keep_test_scores:
        return result
    scores: dict[str, np.ndarray] = {"risk_rank": test_scored["risk_rank"].to_numpy(), "blocked": blocked_guarded}
    scores.update({name: test_scored[col].to_numpy() for name, col in zip(MODEL_ORDER, TRUST_COLUMNS) if col in test_scored})
    scores.update(
        m6_joint=test_scored["trust_m6"].to_numpy() if "trust_m6" in test_scored else None,
        trust_ungated=test_scored["trust_ungated"].to_numpy(),
        trust_session=test_scored["trust_session"].to_numpy(),
        hard_gated=test_scored["hard_gated"].to_numpy(dtype=bool),
    )
    return result, test_score_frame(test_scored, {k: v for k, v in scores.items() if v is not None})


def evaluate_day1_cold_start(pipe: TrustPipeline, prepared: PreparedData) -> dict[str, Any] | None:
    """True Day-1 Onboarding Cold-Start evaluation on held-out unseen users.

    Clears all pre-test history of held-out unseen users prior to `test_start` before recomputing
    causal context (`host_class`, trailing USB/cross-host windows, session state, and M3 hidden
    state all start fresh on Day 1 while preserving seen users' host history and train-fitted maps).
    Reports overall test performance plus onboarding Week-1 (`first_7d`) and Month-1 (`first_30d`).
    """
    splits = prepared.splits
    unseen = splits.unseen_users
    if not unseen or splits.unseen_users_test.empty:
        return None
    test_start = splits.test["timestamp"].min()
    ctx = prepared.ctx
    unseen_test = splits.unseen_users_test
    touched_hosts = set(unseen_test["host_id"].astype(str))
    is_unseen_ctx = ctx["subject_id"].isin(unseen).to_numpy()
    keep = ctx["host_id"].astype(str).isin(touched_hosts).to_numpy() & (
        (~is_unseen_ctx) | (ctx["timestamp"].to_numpy() >= np.datetime64(test_start))
    )
    sub = ctx.loc[keep].drop(columns=[c for c in CONTEXT_COLUMNS if c != "cross_domain_flag"], errors="ignore").copy()
    sub["cross_domain_flag"] = False
    sub_ctx = apply_train_fitted_context(sub, prepared.artifacts["owner_pc_map"], baseline_stats=prepared.artifacts)
    day1_mask = sub_ctx["subject_id"].isin(unseen).to_numpy() & (
        sub_ctx["timestamp"].to_numpy() >= np.datetime64(test_start)
    )
    day1_df = sub_ctx.loc[day1_mask].reset_index(drop=True)
    if day1_df.empty:
        return None
    # `reuse_ctx=False` forces fresh M3 hidden state (`depth = 0`) and fresh session accumulator.
    day1_scored = pipe.score(day1_df, reuse_ctx=False)
    first_ts = day1_scored.groupby("subject_id", observed=True)["timestamp"].transform("min")
    age_days = (day1_scored["timestamp"] - first_ts).dt.total_seconds().to_numpy() / 86400.0
    mask_7d = age_days <= 7.0
    mask_30d = age_days <= 30.0
    return {
        "note": "True Day-1 Onboarding: pre-test history of unseen users removed; M3 state, session risk, "
                "sliding windows, and host ownership claims start from zero at test start.",
        "overall": evaluate_split(day1_scored, pipe.thresholds),
        "first_7d": evaluate_split(day1_scored, pipe.thresholds, rows=mask_7d) if mask_7d.any() else None,
        "first_30d": evaluate_split(day1_scored, pipe.thresholds, rows=mask_30d) if mask_30d.any() else None,
    }


ABLATION_KEYS = (
    "roc_auc", "pr_auc", "recall_at_fpr_0.001", "recall_at_fpr_0.005", "recall_at_fpr_0.01", "recall_at_fpr_0.05",
)


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep the ablation keys, filling absent ones (an FPR with no usable threshold) with None."""
    return {k: metrics.get(k) for k in ABLATION_KEYS}


def module_ablation(scored: pd.DataFrame) -> dict[str, Any]:
    """Table A: each decoupled model alone, the fusion without gates, the gates alone, the full system."""
    y = scored["eval_is_malicious_event"].to_numpy(dtype=bool)
    systems = {name: 1.0 - scored[col].to_numpy() for name, col in zip(MODEL_ORDER, TRUST_COLUMNS) if col in scored}
    if "trust_m6" in scored:  # the second-order joint channel exists only in a six-channel scored frame
        systems["m6_joint"] = 1.0 - scored["trust_m6"].to_numpy()
    systems["Fusion_noGate"] = 1.0 - scored["trust_ungated"].to_numpy()
    systems["HardGates_only"] = scored["hard_gated"].to_numpy(dtype=float)
    systems["Full_System"] = scored["risk_rank"].to_numpy()
    return {name: _compact(compute_low_fpr_metrics(y, risk)) for name, risk in systems.items()}


def decoy_subset_ablation(scored: pd.DataFrame) -> dict[str, Any]:
    """Pure-model separability *inside* the decoy-hit subset (no policy, no asset-name rule)."""
    rows = scored[scored["eval_is_decoy_hit"].to_numpy(dtype=bool)]
    y = rows["eval_is_malicious_event"].to_numpy(dtype=bool)
    return {
        "events": int(len(rows)),
        "malicious": int(y.sum()),
        "benign": int((~y).sum()),
        "Fusion_noGate": _compact(compute_low_fpr_metrics(y, 1.0 - rows["trust_ungated"].to_numpy())),
        "Full_System": _compact(compute_low_fpr_metrics(y, rows["risk_rank"].to_numpy())),
    }


def spedia_without_m2(scored: pd.DataFrame, enabled_gates: tuple[str, ...], fusion: TailRiskFusion | None = None) -> dict[str, Any]:
    """Table C: zero Wazuh / peripheral input (M1+M3+M4+M5, critical-device gate off) on labels that are
    not defined by the Wazuh level. Positives = label & ~`_simulation`, negatives = `_simulation` rows.

    The second-order joint channel reads `usb_mounted` too, so a six-channel frame drops it with M2.
    """
    frame_scores = TrustPipeline._frame_scores(scored)
    for name in ("m2_device", "m6_joint"):
        frame_scores.pop(name, None)
    gated = compute_hard_gates(
        scored, frame_scores, enabled=tuple(g for g in enabled_gates if g not in (GATE_CRITICAL_DEVICE, GATE_EXTREME_USB_SURGE))
    ).mask
    names = [name for name in MODEL_ORDER if name != "m2_device" and f"trust_{name.split('_')[0]}" in scored]
    trust = TrustPipeline._model_matrix(scored, tuple(f"trust_{n.split('_')[0]}" for n in names))
    conf = TrustPipeline._model_matrix(scored, tuple(f"conf_{n.split('_')[0]}" for n in names))
    fitted = fusion is not None and fusion.is_fitted
    if fitted and tuple(names) != fusion.names:  # a six-channel law: refitted without the joint channel
        fusion = fusion.without(*(m for m in fusion.names if m not in names))
    ungated = fusion.fuse(trust, conf) if fitted else fuse_frame_scores(frame_scores)["trust_fused"]
    fused = np.where(gated, 0.0, ungated)
    risks = {
        "without_m2": np.where(gated, 1.0 + (1.0 - ungated), 1.0 - fused),
        "full_m1_to_m5": scored["risk_rank"].to_numpy(),
        "m3_alone": 1.0 - scored["trust_m3"].to_numpy() if "trust_m3" in scored else 1.0 - ungated,
    }
    sim = scored["eval_is_simulation"].to_numpy(dtype=bool)
    attacker = scored["eval_is_attacker_host"].to_numpy(dtype=bool)
    high_risk = scored["eval_is_high_risk_cmd"].to_numpy(dtype=bool) & ~sim
    tamper = scored["eval_is_system_tamper"].to_numpy(dtype=bool) & ~sim
    labels = {
        "attacker_host": attacker,
        "high_risk_command": high_risk,
        "system_tamper": tamper,
        "any_independent_label": attacker | high_risk | tamper,
    }
    out: dict[str, Any] = {
        "definition": "positives = label & ~_simulation, negatives = _simulation rows",
        "positives": {name: int(lab.sum()) for name, lab in labels.items()},
    }
    for variant, risk in risks.items():
        out[variant] = {
            name: _compact(compute_low_fpr_metrics(lab[subset], risk[subset])) for name, lab in labels.items() for subset in [lab | sim]
        }
    return out


def test_only(pipe: TrustPipeline, prepared: PreparedData) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Test-split evaluation of a pipeline (scores, false-block rates, guard-on and guard-off)."""
    guarded = pipe.test_view(prepared.splits.test.index)
    off = pipe.test_view(prepared.splits.test.index, guard=False)  # another decision column, same scores
    return (
        evaluate_split(guarded, pipe.thresholds),
        compute_industrial_false_block_rates(guarded, guarded["decision"].isin(BLOCKING).to_numpy()),
        evaluate_split(off, pipe.thresholds),
        compute_industrial_false_block_rates(off, off["decision"].isin(BLOCKING).to_numpy()),
    )


def purge_summary(block: dict[str, Any], fb: dict[str, Any], block_off: dict[str, Any], fb_off: dict[str, Any]) -> dict[str, Any]:
    """Table B row: ranking metrics plus the operating point with the SA-ZT guard on and off."""
    def op(b: dict[str, Any]) -> dict[str, Any]:
        return {"recall": b["malicious_event"]["blocked_at_operating_point"]["recall"],
                "fpr": b["malicious_event"]["blocked_at_operating_point"]["fpr"]}

    return {
        **_compact(block["malicious_event"]),
        "operating_point_guard_on": op(block),
        "operating_point_guard_off": op(block_off),
        "itadmin_cross_host_logon_false_block": fb["benign_itadmin_cross_host_logon"]["false_block_rate"],
        "decoy_hit_false_block_guard_on": fb["benign_decoy_file_hit"]["false_block_rate"],
        "decoy_hit_false_block_guard_off": fb_off["benign_decoy_file_hit"]["false_block_rate"],
    }


def _scenario_order(keys) -> list[int]:
    """Scenario numbers of `scenario_<n>` keys, ascending."""
    return sorted(int(str(k).split("_")[1]) for k in keys)


def per_scenario_recall(test_scored: pd.DataFrame) -> dict[str, Any]:
    """Per scenario with answer-keyed events in the test split; an insider is `insider_identity`."""
    blocked = test_scored["decision"].isin(BLOCKING).to_numpy()
    out: dict[str, Any] = {}
    malicious = test_scored["eval_is_malicious_event"].to_numpy(dtype=bool)
    scenario_id = test_scored["eval_scenario_id"].to_numpy()
    insiders = insider_identity(test_scored)
    for scenario in (s for s in CERT_SCENARIOS if (malicious & (scenario_id == s)).any()):
        rows = malicious & (scenario_id == scenario)
        users = pd.Series(insiders[rows])
        user_recall = (
            pd.Series(blocked[rows]).groupby(users.to_numpy()).any().mean() if len(users) else float("nan")
        )
        out[f"scenario_{scenario}"] = {
            "malicious_events_in_test": int(rows.sum()),
            "blocked_events": int((rows & blocked).sum()),
            "event_recall": float((rows & blocked).sum() / rows.sum()) if rows.sum() else None,
            "insiders_in_test": int(users.nunique()),
            "insiders": sorted(set(users)),
            "user_recall": float(user_recall) if len(users) else None,
        }
    return out


def evaluate_zero_shot(pipe: TrustPipeline, spedia_scored: pd.DataFrame) -> dict[str, Any]:
    """CERT -> SPEDIA transfer under both evaluation protocols plus per-target breakdowns."""
    scored = spedia_scored.reset_index(drop=True)
    risk = scored["risk_rank"].to_numpy()
    blocked = scored["decision"].isin(BLOCKING).to_numpy()
    high_conf = scored["eval_high_conf_malicious"].to_numpy(dtype=bool)
    simulation = scored["eval_is_simulation"].to_numpy(dtype=bool)
    alert7 = scored["eval_all_alert_ge7"].to_numpy(dtype=bool)
    protocol_a = high_conf | simulation  # high-certainty subset vs `_simulation` baseline
    thresholds = pipe.thresholds
    level = scored["eval_wazuh_level"].to_numpy(dtype=int)
    budgets = [float(b) for b in pipe.config.get("zero_shot", {}).get("target_alert_budgets", [0.01, 0.05])]
    budget_flags = {b: risk >= float(np.quantile(risk, 1.0 - b)) for b in budgets}  # unlabeled stream only
    budget_threshold = float(np.quantile(risk, 1.0 - budgets[0]))
    budget_flag = budget_flags[budgets[0]]

    def target(name: str, mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        return {
            "events": n,
            "blocked_at_cert_operating_point": int((mask & blocked).sum()),
            "detection_rate": float((mask & blocked).sum() / n) if n else None,
            "mean_risk": float(risk[mask].mean()) if n else None,
        }

    sim_blocked = float((simulation & blocked).sum() / max(simulation.sum(), 1))
    from zt_engine.transfer import transfer_settings

    return {
        "transfer_settings": transfer_settings(pipe, scored),
        "ablation_c_without_m2": spedia_without_m2(scored, pipe.enabled_gates, pipe.fusion.without(*zero_peripheral_channels(pipe))),
        "note": "Zero-shot: no SPEDIA labels or events used for fitting; models come from CERT train only.",
        "events": int(len(scored)),
        "protocol_a_high_confidence": {
            "definition": "positives = eval_high_conf_malicious, negatives = _simulation rows",
            **compute_low_fpr_metrics(high_conf[protocol_a], risk[protocol_a]),
            "operating_point": operating_point_metrics(high_conf[protocol_a], blocked[protocol_a].astype(float), 0.5),
        },
        "protocol_b_all_alerts": {
            "definition": "AUXILIARY ONLY: positives = eval_all_alert_ge7 over every row. The label is defined "
                           "by the Wazuh level, which M2 also reads: a proxy-label loop, not evidence of transfer.",
            **compute_low_fpr_metrics(alert7, risk),
            "operating_point": operating_point_metrics(alert7, blocked.astype(float), 0.5),
        },
        "targets_at_cert_operating_point": {
            "high_risk_command": target("high_risk_cmd", scored["eval_is_high_risk_cmd"].to_numpy(dtype=bool)),
            "system_tamper": target("system_tamper", scored["eval_is_system_tamper"].to_numpy(dtype=bool)),
            "attacker_host": target("attacker_host", scored["eval_is_attacker_host"].to_numpy(dtype=bool)),
            "simulation_baseline": target("simulation", simulation),
        },
        "by_command": {
            cmd: {
                "events": int(m.sum()),
                "detection_rate_at_cert_threshold": float((m & blocked).sum() / m.sum()),
                "detection_rate_at_target_budget": float((m & budget_flag).sum() / m.sum()),
                "mean_trust_m2": float(scored.loc[m, "trust_m2"].mean()),
            }
            for cmd in ("nc", "john", "ssh", "ftp", "msfconsole", "nmap", "cat", "ls", "head")
            for m in [scored["asset_id"].astype(str).eq(f"cmd:{cmd}").to_numpy()]
            if m.sum()
        },
        "fixed_threshold_transfer": {
            "note": "CERT-val threshold applied unchanged. The role x time-of-day baselines learned on "
                    "CERT do not transfer (the SPEDIA exercise also runs on weekends), so this over-blocks.",
            "simulation_baseline_block_rate": sim_blocked,
            "simulation_baseline_block_rate_by_wazuh_level": {
                label: float((simulation & level_mask & blocked).sum() / max((simulation & level_mask).sum(), 1))
                for label, level_mask in (
                    ("no_wazuh_alert", level < 0), ("level_below_7", (level >= 0) & (level < 7)), ("level_7_and_above", level >= 7)
                )
            },
            "simulation_no_alert_off_hours_share": float(scored.loc[simulation & (level < 0), "is_off_hours"].mean()),
        },
        "unsupervised_target_budget": {
            "definition": "Threshold = top X% of the unlabeled SPEDIA stream itself (no labels used).",
            "threshold_risk_rank": float(budget_threshold),
            "simulation_flag_rate": float((simulation & budget_flag).sum() / max(simulation.sum(), 1)),
            "recall": {
                name: (float((mask & budget_flag).sum() / mask.sum()) if mask.sum() else None)
                for name, mask in (
                    ("alert_ge7", alert7), ("high_conf_malicious", high_conf),
                    ("high_risk_cmd", scored["eval_is_high_risk_cmd"].to_numpy(dtype=bool)),
                    ("system_tamper", scored["eval_is_system_tamper"].to_numpy(dtype=bool)),
                )
            },
            "by_budget": {
                f"{b:g}": {
                    "simulation_flag_rate": float((simulation & flag).sum() / max(simulation.sum(), 1)),
                    "recall": {
                        name: (float((mask & flag).sum() / mask.sum()) if mask.sum() else None)
                        for name, mask in (
                            ("alert_ge7", alert7), ("high_conf_malicious", high_conf),
                            ("high_risk_cmd", scored["eval_is_high_risk_cmd"].to_numpy(dtype=bool)),
                            ("system_tamper", scored["eval_is_system_tamper"].to_numpy(dtype=bool)),
                        )
                    },
                }
                for b, flag in budget_flags.items()
            },
        },
        "decisions": dict(pd.Series(decision_values(scored["decision"].to_numpy())).value_counts().items()),
        "gate_fires": {str(k): int(v) for k, v in scored.loc[scored["hard_gated"], "gate_reason"].value_counts().items()},
        "thresholds": thresholds,
    }


def online_consistency(verdicts: dict[Any, dict[str, Any]], batch: pd.DataFrame) -> dict[str, float]:
    """Max |online - batch| difference over `verdicts` {row label: online verdict} for every model.

    The channels are taken from the verdicts themselves, so a six-channel run reports the joint
    channel next to the five first-order ones and `fused`.
    """
    from zt_engine.engine.fusion import EXTENDED_MODEL_ORDER

    first = next(iter(verdicts.values()))
    names = tuple(name for name in EXTENDED_MODEL_ORDER if name in first["model_scores"])
    diff = {name: 0.0 for name in (*names, "fused")}
    decisions = 0
    for label, verdict in verdicts.items():
        for name in names:
            diff[name] = max(diff[name], abs(verdict["model_scores"][name][0] - float(batch.at[label, f"trust_{name.split('_')[0]}"])))
        diff["fused"] = max(diff["fused"], abs(verdict["fused"].trust_score - float(batch.at[label, "trust_fused"])))
        decisions += int(verdict["action"] != batch.at[label, "decision"])
    return {**{f"max_abs_diff_{name}": value for name, value in diff.items()}, "decision_mismatches": decisions, "rows": int(len(verdicts))}


def measure_latency(
    pipe: TrustPipeline,
    prepared: PreparedData,
    *,
    n_samples: int = 200,
    seed: int = 0,
    subjects: int = 24,
    include_context_update: bool = True,
    single_thread: bool = False,
) -> dict[str, Any]:
    """Online single-request latency (models + hard gates + fusion + policy + Mock PEP + optional E2E context update) in ms.

    Every event of the sampled subjects is fed to the online scorer in chronological order, so the
    incremental M3 state is exactly what a live deployment would hold; only the sampled test
    events are timed (wall clock and process CPU time). When `include_context_update=True`, also
    times `IncrementalContextUpdater.update` + `OnlineScorer.submit` + `pep.enforce` end-to-end.
    """
    from zt_engine.engine.mock_pep import MockDualLayerPEP, PEPMode
    from zt_engine.online import IncrementalContextUpdater, OnlineScorer

    prev_threads = torch.get_num_threads()
    if single_thread:
        torch.set_num_threads(1)
    try:
        ctx = prepared.ctx
        rng = np.random.RandomState(seed)
        test_positions = prepared.splits.test.index.to_numpy()
        chosen = rng.permutation(sorted(set(prepared.splits.test["subject_id"].astype(str))))[:subjects]
        subject_codes, subject_labels = pd.factorize(ctx["subject_id"])
        subject_codes = np.asarray(subject_codes)
        label_code = {str(label): code for code, label in enumerate(subject_labels)}
        scorer, pep = OnlineScorer(pipe), MockDualLayerPEP(PEPMode.MODE2_DUAL_LAYER)
        ctx_updater = (
            IncrementalContextUpdater(
                owner_pc_map=prepared.artifacts.get("owner_pc_map"),
                host_domain_map=prepared.artifacts.get("host_domain_map"),
                tree_depth=prepared.artifacts.get("tree_depth"),
            )
            if include_context_update
            else None
        )
        timed, cpu_timed, ctx_timed, e2e_timed, online = [], [], [], [], {}
        for subject in chosen:
            stream = ctx[subject_codes == label_code[str(subject)]]
            candidates = stream.index[stream.index.isin(test_positions)].to_numpy()
            picks = set(rng.choice(candidates, size=min(max(n_samples // max(len(chosen), 1), 1), len(candidates)), replace=False))
            for label, row in stream.iterrows():
                row_dict = row.to_dict()
                if ctx_updater is not None:
                    t_ctx0 = time.perf_counter()
                    ctx_updater.update(row_dict)
                    dt_ctx = (time.perf_counter() - t_ctx0) * 1000.0
                else:
                    dt_ctx = 0.0
                started, cpu_started = time.perf_counter(), time.process_time()
                verdict = scorer.submit(row_dict)
                if label in picks:
                    pep.enforce(subject, str(row_dict["asset_id"]), verdict["action"], asset_sensitivity=int(row_dict["asset_sensitivity"]))
                    dt_scorer = (time.perf_counter() - started) * 1000.0
                    timed.append(dt_scorer)
                    cpu_timed.append((time.process_time() - cpu_started) * 1000.0)
                    if ctx_updater is not None:
                        ctx_timed.append(dt_ctx)
                        e2e_timed.append(dt_ctx + dt_scorer)
                    online[label] = verdict
        ms = np.array(timed)
        labels = np.fromiter(online, dtype=np.int64)
        batch = pipe._score_context().loc[labels].copy()
        batch["decision"] = pipe.decide(batch)
        out: dict[str, Any] = {
            "single_request_mean_ms": float(ms.mean()),
            "single_request_p50_ms": float(np.percentile(ms, 50)),
            "single_request_p95_ms": float(np.percentile(ms, 95)),
            "single_request_max_ms": float(ms.max()),
            "single_request_cpu_mean_ms": float(np.mean(cpu_timed)),
            "single_request_cpu_p95_ms": float(np.percentile(cpu_timed, 95)),
            "single_request_samples": int(len(ms)),
            "torch_threads_measured": int(torch.get_num_threads()),
            "consistency_online_vs_batch": online_consistency(online, batch),
            "note": "Online path: incremental per-subject M3 state, no DataFrame on the hot path; "
                    "every event of the sampled subjects is replayed in order, only test events are timed.",
        }
        if ctx_updater is not None and e2e_timed:
            ctx_arr = np.array(ctx_timed)
            e2e_arr = np.array(e2e_timed)
            out.update(
                {
                    "e2e_context_update_mean_ms": float(ctx_arr.mean()),
                    "e2e_context_update_p95_ms": float(np.percentile(ctx_arr, 95)),
                    "e2e_single_request_mean_ms": float(e2e_arr.mean()),
                    "e2e_single_request_p50_ms": float(np.percentile(e2e_arr, 50)),
                    "e2e_single_request_p95_ms": float(np.percentile(e2e_arr, 95)),
                    "e2e_single_request_max_ms": float(e2e_arr.max()),
                }
            )
        return out
    finally:
        if single_thread:
            torch.set_num_threads(prev_threads)


def ckpt_dir_check(base: Path, config: dict[str, Any]) -> Path:
    """Where `run_mvp` keeps the last fitted pipeline (used by the `ZT_RESUME=1` debugging aid)."""
    return base / config["outputs"]["checkpoints_dir"] / "trust_pipeline.pt"


def run_mvp(
    config_path: str | Path,
    *,
    base_dir: str | Path = ".",
    skip_ablation_b: bool = False,
    eval_checkpoint: bool = False,
) -> dict[str, Any]:
    """Train + evaluate on the CERT subset, then zero-shot transfer to SPEDIA; write JSON/MD reports."""
    from zt_engine.etl.build_parquet import load_canonical

    base = Path(base_dir)
    started = time.perf_counter()
    config = load_config(base / config_path if not Path(config_path).is_absolute() else config_path)
    primary_purge = bool(config.get("training", {}).get("purge_train_malicious", False))
    do_ablation_b = bool(config.get("evaluation", {}).get("run_ablation_b", True)) and not skip_ablation_b and not eval_checkpoint
    proc, out_cfg = config["processed_data"], config["outputs"]
    vocab_path = base / proc["vocab_maps_json"]
    out_dir = base / out_cfg["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = base / out_cfg["checkpoints_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[run_mvp] Loading CERT ({proc['cert_parquet']}) ...", flush=True)
    MEMORY_TIMELINE.clear()
    cert, topology = load_cert_stream(config, base, vocab_path)
    memory_probe("load: CERT parquet(s) decoded")
    print(f"[run_mvp] Loaded {len(cert):,} rows ({cert['subject_id'].nunique()} users). Preparing causal context & splits ...", flush=True)
    prepared = prepare_cert(cert, config, topology_source=topology)
    # Only Ablation B reads the raw stream again: it reloads it, so the largest frame of the run is
    # not held (on top of the context-injected copy and the splits) through the whole evaluation.
    cert = topology = None
    gc.collect()
    ckpt_path = ckpt_dir_check(base, config)
    resume = (os.environ.get("ZT_RESUME") == "1") or eval_checkpoint
    if resume and ckpt_path.exists():
        print(f"[run_mvp] Hot-loading saved checkpoint ({ckpt_path}) for fast re-evaluation (skipping fit & Ablation B) ...", flush=True)
        pipe = TrustPipeline.load(ckpt_path)
        pipe._ctx_frame = prepared.ctx
        pipe._ctx_scored = None
    else:
        if resume:
            print(f"[run_mvp] Warning: checkpoint not found at {ckpt_path}; falling back to full primary fit.", flush=True)
            resume = False
        six = bool(config.get("models", {}).get("m6_joint", {}).get("enabled", True))
        print(f"[run_mvp] Fitting M1..M5{' + M6 joint' if six else ''} + val calibration (device={config['project'].get('device', 'auto')}, purge={primary_purge}) ...", flush=True)
        pipe = TrustPipeline(config).fit(prepared)
        pipe.save(ckpt_path)
    m3_dev = str(pipe.models["m3_behavior"].device) if "m3_behavior" in pipe.models else str(config["project"].get("device", "cpu"))
    print(f"[run_mvp] Primary model ready (fit_seconds={pipe.fit_seconds:.1f}s, device={m3_dev}). Evaluating CERT ...", flush=True)

    results, test_scores = evaluate_cert(pipe, prepared, keep_test_scores=True)
    memory_probe("eval: CERT scored and evaluated")
    # Per-event test scores: the input of the user-level bootstrap and the DeLong tests, persisted
    # before anything else so the significance tables never need a second scoring of the stream.
    write_test_scores(out_dir / "test_scores_t01.parquet", test_scores)
    del test_scores
    print("[run_mvp] Evaluating CERT -> SPEDIA transfer ...", flush=True)
    spedia_started = time.perf_counter()
    spedia = load_canonical(base / proc["spedia_parquet"], vocab_path, dataset_key="spedia")
    spedia_scored = pipe.score_spedia(spedia)
    spedia_seconds = time.perf_counter() - spedia_started
    results["zero_shot_cert_to_spedia"] = evaluate_zero_shot(pipe, spedia_scored)

    print("[run_mvp] Measuring online single-request latency & consistency ...", flush=True)
    lat_kwargs = {"subjects": 4, "n_samples": 32} if (resume and eval_checkpoint) else {}
    results["latency"] = {
        **measure_latency(pipe, prepared, **lat_kwargs),
        "batch_amortized_cert_ms_per_event": 1000.0 * pipe.batch_scoring_seconds / max(pipe.batch_scoring_events, 1),
        "batch_amortized_spedia_ms_per_event": 1000.0 * spedia_seconds / max(len(spedia_scored), 1),
    }
    memory_probe("eval: latency measured")
    results["topology_fit"] = {k: v for k, v in prepared.artifacts.items() if k in ("fit_scope", "fit_users", "fit_rows", "fit_split")} | {
        "owned_hosts": len(prepared.artifacts["owner_pc_map"]),
        "host_owner_known_rate": float(prepared.ctx["host_owner_known"].mean()),
    }
    results["fusion"] = {**pipe.fusion_report, "comparison_on_val": pipe.fusion.comparison}
    results["active_models"] = list(pipe.active_models)
    results["m6_fit_log"] = getattr(pipe.models.get("m6_joint"), "fit_log", None)
    results["m3_feature_columns"] = pipe.m3_feature_columns()
    results["fusion_input_columns"] = pipe.fusion_input_columns()
    results["device"] = str(pipe.models["m3_behavior"].device) if "m3_behavior" in pipe.models else str(config["project"].get("device", "cpu"))
    results["torch_threads"] = torch.get_num_threads()

    # Persist primary checkpoint and replay inputs *before* Ablation B so nothing is lost on timeout
    # and large primary DataFrames can be released before the secondary fit (keeps Colab T4 RAM safe).
    pipe.save(ckpt_dir / "trust_pipeline.pt")
    prepared.ctx.to_parquet(ckpt_dir / "replay_context.parquet", compression="zstd")
    spedia_scored.to_parquet(ckpt_dir / "replay_spedia_scored.parquet", compression="zstd")
    del spedia, spedia_scored

    # Table B: compare fully unsupervised (purge=False) vs Clean-Baseline (purge=True).
    primary_summary = purge_summary(
        results["test"], results["test_false_block_rates"],
        results["test_policy_guard_off"], results["false_block_rates_guard_off"],
    )
    pipe._ctx_scored = None
    pipe._ctx_frame = None
    del prepared
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    memory_probe("primary evaluation released")

    if do_ablation_b and not resume:
        alt_prepared, alt_pipe = None, None
        try:
            alt_purge = not primary_purge
            print(f"[run_mvp] Running Ablation B secondary fit (purge_train_malicious={alt_purge}) ...", flush=True)
            alt_config = {**config, "training": {**config.get("training", {}), "purge_train_malicious": alt_purge}}
            alt_cert, alt_topology = load_cert_stream(config, base, vocab_path)
            alt_prepared = prepare_cert(alt_cert, alt_config, topology_source=alt_topology)
            del alt_cert, alt_topology
            alt_pipe = TrustPipeline(alt_config).fit(alt_prepared)
            alt_summary = purge_summary(*test_only(alt_pipe, alt_prepared))
            results["ablation_b_purge_train_malicious"] = {
                "primary_purge_train_malicious": primary_purge,
                "true_clean_baseline": primary_summary if primary_purge else alt_summary,
                "false_fully_unsupervised": alt_summary if primary_purge else primary_summary,
            }
        finally:
            set_purge_train_malicious(primary_purge)
            del alt_pipe, alt_prepared
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        results["ablation_b_purge_train_malicious"] = {
            "skipped": True,
            "primary_purge_train_malicious": primary_purge,
            "true_clean_baseline": primary_summary if primary_purge else None,
            "false_fully_unsupervised": None if primary_purge else primary_summary,
        }
    gc.collect()

    results["peak_memory_mb"] = peak_memory_mb()
    results["memory_timeline"] = list(MEMORY_TIMELINE) + [{"stage": "end of run", "rss_mb": process_memory_mb()[0], "peak_mb": results["peak_memory_mb"]}]
    results["total_runtime_seconds"] = time.perf_counter() - started
    (out_dir / "mvp_metrics.json").write_text(json.dumps(to_jsonable(results), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "mvp_summary.md").write_text(render_summary_md(results), encoding="utf-8")
    print(f"[run_mvp] Completed in {results['total_runtime_seconds']:.1f}s | peak_memory={results['peak_memory_mb']:.0f} MB | outputs -> {out_dir}", flush=True)
    return results


def decision_values(actions: np.ndarray) -> list[str]:
    """Stable string labels (`"BLOCK"`, ...) independent of the Enum repr."""
    return [a.value if hasattr(a, "value") else str(a) for a in np.asarray(actions, dtype=object)]


def load_cert_stream(config: dict[str, Any], base: Path, vocab_path: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The evaluated CERT frame and, for a user subset, the full stream its topology is fitted on."""
    from zt_engine.etl.build_parquet import load_canonical

    proc = config["processed_data"]
    cert = load_canonical(base / proc["cert_parquet"], vocab_path)
    topology = None
    if config.get("context", {}).get("owner_fit_scope", "full_train") == "full_train":
        full_parquet = proc.get("cert_full_parquet", proc["cert_parquet"])
        if Path(proc["cert_parquet"]).name != Path(full_parquet).name:
            topology = load_topology_source(base / full_parquet)
    return cert, topology


def load_topology_source(full_parquet: str | Path) -> pd.DataFrame:
    """Topology-fitting columns of the full CERT stream (no labels, no device alert channel)."""
    import pyarrow.parquet as pq

    from zt_engine.etl.build_parquet import CERT_KEY, _decode, load_vocab

    # The two label columns exist only so that fitting can purge answer-keyed malicious events
    # ("normal logins only"); `prepare_cert` never merges them into the evaluated frame.
    columns = [
        "timestamp", "subject_id", "host_id", "action_canonical", "subject_role_tier",
        "subject_domain", "subject_supervisor_id", "subject_ldap_active", "event_seq", "cross_domain_flag",
        "usb_mounted", "eval_is_malicious_event", "eval_is_insider_window",
    ]
    table = pq.read_table(full_parquet, columns=[c for c in columns if c in pq.read_schema(full_parquet).names])
    return _decode(table.to_pandas(), CERT_KEY, load_vocab(Path(full_parquet).with_name("vocab_and_maps.json")))


def _pct(value: Any) -> str:
    return "n/a" if value is None else f"{100.0 * float(value):.2f}%"


def zero_peripheral_channels(pipe: "TrustPipeline") -> tuple[str, ...]:
    """Channels removed for the zero-Wazuh / zero-peripheral audit: M2, plus the joint channel in a
    six-channel pipeline (it reads `usb_mounted` as well)."""
    return ("m2_device",) + (("m6_joint",) if getattr(pipe, "m6_enabled", False) else ())


def _ablation_table(title: str, rows: dict[str, Any], note: str = "") -> list[str]:
    lines = ["", f"## {title}", ""]
    if note:
        lines += [f"_{note}_", ""]
    lines += ["| System | ROC-AUC | PR-AUC | R@0.1% | R@0.5% | R@1% | R@5% |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, m in rows.items():
        if m.get("roc_auc") is None or m.get("roc_auc") != m.get("roc_auc"):
            continue  # a label with no positives / no negatives has no curve
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {_pct(m['recall_at_fpr_0.001'])} | "
            f"{_pct(m['recall_at_fpr_0.005'])} | {_pct(m['recall_at_fpr_0.01'])} | {_pct(m['recall_at_fpr_0.05'])} |"
        )
    return lines


def render_summary_md(results: dict[str, Any]) -> str:
    test = results["test"]["malicious_event"]
    cold = results["test_unseen_users_cold_start"]["malicious_event"]
    zero = results["zero_shot_cert_to_spedia"]
    fb = results["test_false_block_rates"]
    off, fbo = results["test_policy_guard_off"], results["false_block_rates_guard_off"]
    abl_c = zero["ablation_c_without_m2"]
    purge_b = results["ablation_b_purge_train_malicious"]
    lines = [
        f"# T01 MVP Summary ({results.get('device', 'cpu')})",
        "",
        f"- Runtime: {results['total_runtime_seconds']:.1f}s (fit {results['fit_seconds']:.1f}s), peak memory: {results['peak_memory_mb']:.0f} MB",
        f"- Test events: {results['test']['events']} (positives: {test['positives']} malicious events)",
        "",
        "| Slice | ROC-AUC | PR-AUC | R@0.1% | R@0.5% | R@1% | R@5% | Event recall @op | FPR @op |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, block in (
        ("Val", results["val"]["malicious_event"]),
        ("Test", test),
        ("Test (seen users)", results["test_seen_users"]["malicious_event"]),
        ("Test (unseen users, cold start)", cold),
    ):
        op = block["blocked_at_operating_point"]
        lines.append(
            f"| {name} | {block['roc_auc']:.4f} | {block['pr_auc']:.4f} | {_pct(block.get('recall_at_fpr_0.001'))} | {_pct(block.get('recall_at_fpr_0.005'))} | "
            f"{_pct(block.get('recall_at_fpr_0.01'))} | {_pct(block.get('recall_at_fpr_0.05'))} | {_pct(op['recall'])} | {_pct(op['fpr'])} |"
        )
    if "rcad_ml_vs_full" in results:
        comp = results["rcad_ml_vs_full"]
        lines += [
            "",
            "## RCAD-ML (Pure Learning Layer) vs RCAD-Full (+ Auto-Admitted Gates)",
            "",
            "| Variant | ROC-AUC | PR-AUC | R@0.1% | R@0.5% | R@1% | @op Recall / FPR | ITAdmin Logon FB |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, label in (("rcad_ml", "RCAD-ML (no hard gates)"), ("rcad_full", "RCAD-Full (+ auto-admitted gates)")):
            row = comp[key]
            tm = row["test"]
            op = tm["blocked_at_operating_point"]
            it_fb = row["test_false_block_rates"]["benign_itadmin_cross_host_logon"]["false_block_rate"]
            lines.append(
                f"| {label} | {tm['roc_auc']:.4f} | {tm['pr_auc']:.4f} | {_pct(tm.get('recall_at_fpr_0.001'))} | "
                f"{_pct(tm.get('recall_at_fpr_0.005'))} | {_pct(tm.get('recall_at_fpr_0.01'))} | "
                f"{_pct(op['recall'])} / {_pct(op['fpr'])} | {_pct(it_fb)} |"
            )
    if results.get("test_day1_onboarding_cold_start"):
        day1 = results["test_day1_onboarding_cold_start"]
        lines += [
            "",
            "## True Day-1 Onboarding Cold-Start (Unseen Users, Zero Pre-Test State)",
            "",
            "| Window | Events | Users | ROC-AUC | PR-AUC | R@1% | @op Recall | @op FPR | Benign Block Rate |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, label in (("overall", "All test"), ("first_7d", "First 7 days"), ("first_30d", "First 30 days")):
            blk = day1.get(key)
            if not blk:
                continue
            bm = blk["malicious_event"]
            op = bm["blocked_at_operating_point"]
            auc_s = "n/a" if bm.get("roc_auc") is None or bm["roc_auc"] != bm["roc_auc"] else f"{bm['roc_auc']:.4f}"
            pr_s = "n/a" if bm.get("pr_auc") is None or bm["pr_auc"] != bm["pr_auc"] else f"{bm['pr_auc']:.4f}"
            lines.append(
                f"| {label} | {blk['events']} | {blk['users']} | {auc_s} | {pr_s} | "
                f"{_pct(bm.get('recall_at_fpr_0.01'))} | {_pct(op['recall'])} | {_pct(op['fpr'])} | {_pct(blk.get('benign_block_rate'))} |"
            )
    lines += [
        "",
        "## Industrial false-block rates on test (at the val-calibrated operating point)",
        "",
        "| Population | Events | False-block rate |",
        "| --- | --- | --- |",
    ]
    for key, label in (
        ("benign_itadmin_cross_host_logon", "Benign ITAdmin cross-PC logons"),
        ("benign_itadmin_all_cross_host_events", "Benign ITAdmin, all cross-PC events"),
        ("benign_decoy_file_hit", "Benign decoy file hits (all roles)"),
        ("benign_employee_decoy_file_hit", "Benign decoy file hits (non-admin employees)"),
        ("benign_overall", "Benign overall"),
    ):
        lines.append(f"| {label} | {fb[key]['events']} | {_pct(fb[key]['false_block_rate'])} |")
    lines += ["", "## Per-scenario (test, malicious events)", "", "| Scenario | Events in test | Blocked | Event recall | Insiders | User recall |", "| --- | --- | --- | --- | --- | --- |"]
    for scenario in _scenario_order(results["per_scenario"]):
        s = results["per_scenario"][f"scenario_{scenario}"]
        lines.append(
            f"| S{scenario} | {s['malicious_events_in_test']} | {s['blocked_events']} | {_pct(s['event_recall'])} | {s['insiders_in_test']} | {_pct(s['user_recall'])} |"
        )
    if "pre_exfiltration_lead_time" in results:
        lead = results["pre_exfiltration_lead_time"]
        rows = [("Overall", lead["overall"]), *((f"S{s}", lead["by_scenario"][f"scenario_{s}"]) for s in _scenario_order(lead["by_scenario"]))]
        lines += [
            "",
            "## Pre-Exfiltration Lead Time (BTCE-aligned, test insiders)",
            "",
            "| Scope | Insiders | Detected | Pre-Exfil Rate | Median Lead Before End (h) | Median MTTD (min) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for label, row in rows:
            lh = "n/a" if row["median_lead_time_before_end_hours"] is None else f"{row['median_lead_time_before_end_hours']:.2f}"
            mttd = "n/a" if row["median_mttd_minutes"] is None else f"{row['median_mttd_minutes']:.1f}"
            lines.append(
                f"| {label} | {row['insiders_in_test']} | {row['insiders_detected']} | {_pct(row['pre_exfil_rate'])} | {lh} | {mttd} |"
            )
    u2_abl = results.get("ablation_u2_session_risk", {})
    lines += [
        "",
        *_ablation_table("Ablation A: CERT test, per module", results["ablation_a_cert_test_modules"]),
        *(
            _ablation_table(
                "Ablation U2: Decaying Session Risk Accumulator (CERT test)",
                {k: v for k, v in u2_abl.items() if isinstance(v, dict)},
                f"enabled={u2_abl.get('enabled')}, half_life={u2_abl.get('half_life_sec')}s, carry={u2_abl.get('carry_weight')}",
            )
            if u2_abl else []
        ),
        *_ablation_table(
            "Ablation A: decoy-hit subset only (pure model scores, no policy)",
            {k: v for k, v in results["ablation_a_decoy_hit_subset"].items() if isinstance(v, dict)},
            f"decoy-hit events = {results['ablation_a_decoy_hit_subset']['events']} "
            f"(malicious {results['ablation_a_decoy_hit_subset']['malicious']})",
        ),
        "",
        "## SA-ZT own-host read-only guard on vs off (CERT test, identical scores)", "",
        "| Setting | Event recall @op | FPR @op | ITAdmin cross-PC logon FB | decoy-hit FB |",
        "| --- | --- | --- | --- | --- |",
        f"| guard on | {_pct(test['blocked_at_operating_point']['recall'])} | {_pct(test['blocked_at_operating_point']['fpr'])} | "
        f"{_pct(fb['benign_itadmin_cross_host_logon']['false_block_rate'])} | {_pct(fb['benign_decoy_file_hit']['false_block_rate'])} |",
        f"| guard off (pure threshold) | {_pct(off['malicious_event']['blocked_at_operating_point']['recall'])} | "
        f"{_pct(off['malicious_event']['blocked_at_operating_point']['fpr'])} | "
        f"{_pct(fbo['benign_itadmin_cross_host_logon']['false_block_rate'])} | {_pct(fbo['benign_decoy_file_hit']['false_block_rate'])} |",
        "",
        "## Ablation B: are the 2010 answer keys purged from training? (CERT test)", "",
        *(
            [
                "| Setting | ROC-AUC | PR-AUC | R@0.1% | R@1% | Recall @op (guard on / off) |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| purge = true (clean-baseline) | {purge_b['true_clean_baseline']['roc_auc']:.4f} | {purge_b['true_clean_baseline']['pr_auc']:.4f} | "
                f"{_pct(purge_b['true_clean_baseline']['recall_at_fpr_0.001'])} | {_pct(purge_b['true_clean_baseline']['recall_at_fpr_0.01'])} | "
                f"{_pct(purge_b['true_clean_baseline']['operating_point_guard_on']['recall'])} / {_pct(purge_b['true_clean_baseline']['operating_point_guard_off']['recall'])} |",
                f"| purge = false (fully unsupervised) | {purge_b['false_fully_unsupervised']['roc_auc']:.4f} | {purge_b['false_fully_unsupervised']['pr_auc']:.4f} | "
                f"{_pct(purge_b['false_fully_unsupervised']['recall_at_fpr_0.001'])} | {_pct(purge_b['false_fully_unsupervised']['recall_at_fpr_0.01'])} | "
                f"{_pct(purge_b['false_fully_unsupervised']['operating_point_guard_on']['recall'])} / {_pct(purge_b['false_fully_unsupervised']['operating_point_guard_off']['recall'])} |",
            ]
            if not purge_b.get("skipped") and purge_b.get("true_clean_baseline") and purge_b.get("false_fully_unsupervised")
            else [f"_Skipped (`--skip-ablation-b` or `evaluation.run_ablation_b: false`); primary run used `purge_train_malicious={purge_b.get('primary_purge_train_malicious')}`._"]
        ),
        *_ablation_table("Ablation C: SPEDIA without M2 (zero Wazuh input), independent labels", abl_c["without_m2"], abl_c["definition"]),
        *_ablation_table("Ablation C: SPEDIA full M1..M5, the same independent labels", abl_c["full_m1_to_m5"]),
        *_ablation_table("Ablation C: SPEDIA M3 alone, the same independent labels", abl_c["m3_alone"]),
        "## CERT -> SPEDIA zero-shot",
        "",
        f"- Protocol A (high-confidence vs `_simulation`): ROC-AUC {zero['protocol_a_high_confidence']['roc_auc']:.4f}, PR-AUC {zero['protocol_a_high_confidence']['pr_auc']:.4f}",
        f"- Protocol B (all alerts >= 7): ROC-AUC {zero['protocol_b_all_alerts']['roc_auc']:.4f}, PR-AUC {zero['protocol_b_all_alerts']['pr_auc']:.4f}",
        f"- Detection with the CERT threshold applied unchanged: high-risk command {_pct(zero['targets_at_cert_operating_point']['high_risk_command']['detection_rate'])}, "
        f"system tamper {_pct(zero['targets_at_cert_operating_point']['system_tamper']['detection_rate'])}, "
        f"`_simulation` baseline block rate {_pct(zero['fixed_threshold_transfer']['simulation_baseline_block_rate'])} "
        f"(this threshold does not transfer: CERT role x time-of-day baselines do not fit the SPEDIA exercise calendar)",
        f"- Detection with the threshold set at the top 1% of the unlabeled SPEDIA stream (no labels): "
        + ", ".join(f"{name} {_pct(value)}" for name, value in zero["unsupervised_target_budget"]["recall"].items())
        + f"; `_simulation` flag rate {_pct(zero['unsupervised_target_budget']['simulation_flag_rate'])}",
        f"- Latency: single request mean {results['latency']['single_request_mean_ms']:.2f} ms (p95 {results['latency']['single_request_p95_ms']:.2f} ms); "
        f"batch amortized {results['latency']['batch_amortized_cert_ms_per_event']:.3f} ms/event (CERT), "
        f"{results['latency']['batch_amortized_spedia_ms_per_event']:.3f} ms/event (SPEDIA)",
        "",
        "## Hard gates",
        "",
    ]
    lines += [f"- enabled `{g}`: {results['hard_gates']['descriptions'][g]} (benign val rate {results['hard_gates']['benign_val_rate'][g]:.2e})" for g in results["hard_gates"]["enabled"]]
    lines += [f"- disabled `{g}`: benign val rate {rate:.2e} exceeded the budget" for g, rate in results["hard_gates"]["disabled_benign_val_rate"].items()]
    return "\n".join(lines) + "\n"
