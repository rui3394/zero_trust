"""CERT -> SPEDIA transfer at three adaptation levels, each with and without the peripheral channels.

* strict        : CERT parameters and CERT-validation thresholds, unchanged.
* unsupervised  : the first `fraction` of the *unlabeled* target stream re-estimates the M5 time
                  profiles / isolation forest and the risk working point. No label is read.
* few-shot      : that share of *labelled* target rows fits non-negative fusion weights and the
                  working point; metrics are computed on the remaining rows.

Labels are opened only after adaptation, to score the result. Every variant is reported for the
full system (every active channel) and for `without_m2` (zero Wazuh / peripheral input,
critical-device gate off), on labels that are not defined by the Wazuh level.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from zt_engine.engine.fusion import MODEL_ORDER, TailRiskFusion
from zt_engine.eval.metrics import compute_low_fpr_metrics
from zt_engine.models.base import FrameScores
from zt_engine.models.m5_context import ContextTrustModel

# The five-channel reference layout. A six-channel pipeline extends `full_m1_to_m5` with the joint
# channel and drops it from `without_m2` as well, because it also reads `usb_mounted`.
ZERO_PERIPHERAL_CHANNELS: tuple[str, ...] = ("m2_device", "m6_joint")
VARIANTS: dict[str, tuple[str, ...]] = {
    "without_m2": tuple(n for n in MODEL_ORDER if n not in ZERO_PERIPHERAL_CHANNELS),
    "full_m1_to_m5": tuple(MODEL_ORDER),
}
LABELS: tuple[str, ...] = ("attacker_host", "high_risk_command", "system_tamper")
METRIC_KEYS = ("roc_auc", "pr_auc", "recall_at_fpr_0.001", "recall_at_fpr_0.005", "recall_at_fpr_0.01", "recall_at_fpr_0.05")
GATE_CRITICAL_DEVICE = "GATE_CRITICAL_DEVICE"


def active_channels(pipe: Any) -> tuple[str, ...]:
    """Every channel the fitted pipeline scores (five, or six with the joint channel)."""
    return tuple(getattr(pipe, "active_models", MODEL_ORDER))


def variants_for(pipe: Any) -> dict[str, tuple[str, ...]]:
    """The two reported variants for this pipeline's channel layout."""
    active = active_channels(pipe)
    return {"without_m2": tuple(n for n in active if n not in ZERO_PERIPHERAL_CHANNELS), "full_m1_to_m5": active}


def restricted_law(fusion: TailRiskFusion, names: tuple[str, ...]) -> TailRiskFusion:
    """The fusion law restricted to `names`: itself when they already match, else refitted without the rest."""
    if tuple(names) == tuple(fusion.names):
        return fusion
    return fusion.without(*(m for m in fusion.names if m not in names))


def without_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip every `eval_*` column. Unsupervised adaptation must only ever see the result."""
    return frame.drop(columns=[c for c in frame.columns if str(c).startswith("eval_")], errors="ignore")


def independent_labels(rest: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Positives = label & ~`_simulation`; returns them with the `_simulation` mask (the negatives)."""
    sim = rest["eval_is_simulation"].to_numpy(dtype=bool)
    labels = {
        "attacker_host": rest["eval_is_attacker_host"].to_numpy(dtype=bool) & ~sim,
        "high_risk_command": rest["eval_is_high_risk_cmd"].to_numpy(dtype=bool) & ~sim,
        "system_tamper": rest["eval_is_system_tamper"].to_numpy(dtype=bool) & ~sim,
    }
    labels["any_independent_label"] = labels["attacker_host"] | labels["high_risk_command"] | labels["system_tamper"]
    return labels, sim


def fused_risk(
    pipe: Any,
    frame: pd.DataFrame,
    names: tuple[str, ...],
    m5: ContextTrustModel | None = None,
    fusion_override: Any | None = None,
) -> np.ndarray:
    """Fused risk for the models in `names` (hard-gated events rank above 1), optionally an adapted M5/fusion."""
    scores = pipe._frame_scores(frame)
    if m5 is not None:
        s = m5.score_columns(m5.columns_of(frame))
        scores["m5_context"] = FrameScores(s.trust, s.confidence, s.hard_gate, s.reasons)
    scores = {name: scores[name] for name in names}
    from zt_engine.engine.gates import compute_hard_gates

    enabled = tuple(g for g in pipe.enabled_gates if "m2_device" in names or g != GATE_CRITICAL_DEVICE)
    gated = compute_hard_gates(frame, scores, enabled=enabled).mask
    base_fusion = fusion_override if fusion_override is not None else pipe.fusion
    fusion = restricted_law(base_fusion, tuple(names))
    ungated = fusion.fuse(np.column_stack([scores[n].trust for n in names]), np.column_stack([scores[n].confidence for n in names]))
    return np.where(gated, 1.0 + (1.0 - ungated), 1.0 - ungated)


def _report(risk: np.ndarray, labels: dict[str, np.ndarray], sim: np.ndarray, threshold: float) -> dict[str, Any]:
    out: dict[str, Any] = {"labels": {}}
    for name, lab in labels.items():
        metrics = compute_low_fpr_metrics(lab[sim | lab], risk[sim | lab])
        out["labels"][name] = {k: metrics.get(k) for k in METRIC_KEYS}
    blocked = risk >= threshold
    out["operating_point"] = {
        "threshold_risk": float(threshold),
        "simulation_block_rate": float((blocked & sim).sum() / max(sim.sum(), 1)),
        **{f"blocked_{name}": float((blocked & lab).sum() / max(lab.sum(), 1)) for name, lab in labels.items()},
    }
    return out


def transfer_settings(pipe: Any, scored: pd.DataFrame, *, fraction: float = 0.2, seed: int = 42, shares: tuple[float, ...] = (0.01, 0.05)) -> dict[str, Any]:
    """All transfer settings on one holdout (the last `1 - fraction` of the target stream)."""
    target_fpr = float(pipe.config.get("calibration", {}).get("target_val_fpr", 0.01))
    active = active_channels(pipe)
    variants = variants_for(pipe)
    trust_columns = tuple(f"trust_{n.split('_')[0]}" for n in active)
    conf_columns = tuple(f"conf_{n.split('_')[0]}" for n in active)
    frame = scored.sort_values("timestamp", kind="stable")
    cut = int(len(frame) * fraction)
    head, rest = frame.iloc[:cut], frame.iloc[cut:]
    labels, sim = independent_labels(rest)
    out: dict[str, Any] = {"holdout": {"fraction": round(1.0 - fraction, 3), "events": int(len(rest)), "positives": {k: int(v.sum()) for k, v in labels.items()}}}

    # ---- 1. strict zero-shot: CERT thresholds applied unchanged ------------------------------
    out["strict_zero_shot"] = {}
    for variant, names in variants.items():
        out["strict_zero_shot"][variant] = _report(fused_risk(pipe, rest, names), labels, sim, 1.0 - pipe.policy.block_trust)

    # ---- 2. unsupervised target adaptation: no label is read ---------------------------------
    head_unlabeled = without_labels(head)
    m5_target = ContextTrustModel(seed=pipe.seed).fit(head_unlabeled)
    head_scores = pipe._frame_scores(head)
    m5_head_s = m5_target.score_columns(m5_target.columns_of(head_unlabeled))
    head_scores["m5_context"] = FrameScores(m5_head_s.trust, m5_head_s.confidence, m5_head_s.hard_gate, m5_head_s.reasons)
    head_trust = np.column_stack([head_scores[n].trust for n in active])
    head_conf = np.column_stack([head_scores[n].confidence for n in active])
    target_fusion = TailRiskFusion(
        names=active,
        tail_mass=pipe.fusion.tail_mass,
        weights=pipe.fusion.weights,
        modes=(pipe.fusion.mode or "noisy_or",),
        fixed_mode=pipe.fusion.mode or "noisy_or",
        seed=pipe.seed,
        corroborated_channels=getattr(pipe.fusion, "corroborated_channels", ()),
        corroboration_p_threshold=getattr(pipe.fusion, "corroboration_p_threshold", 0.20),
    ).fit(head_trust, head_conf, np.ones(len(head), dtype=bool), np.zeros(len(head), dtype=bool))
    out["unsupervised_target_adapted"] = {}
    for variant, names in variants.items():
        head_risk = fused_risk(pipe, head, names, m5_target, target_fusion)
        threshold = float(np.quantile(head_risk[head_risk <= 1.0], 1.0 - target_fpr))
        out["unsupervised_target_adapted"][variant] = _report(
            fused_risk(pipe, rest, names, m5_target, target_fusion), labels, sim, threshold
        )

    # ---- 3. few-shot: labelled target rows fit the weights and the working point -------------
    positive = labels["any_independent_label"]
    for share in shares:
        pick = np.random.RandomState(seed).rand(len(rest)) < share
        key = f"few_shot_{share:g}"
        out[key] = {"labelled_rows": int(pick.sum())}
        for variant, names in variants.items():
            trust = np.column_stack([rest[c].to_numpy(dtype=float) for c, n in zip(trust_columns, active) if n in names])
            conf = np.column_stack([rest[c].to_numpy(dtype=float) for c, n in zip(conf_columns, active) if n in names])
            law = restricted_law(pipe.fusion, names)
            tail = np.clip(law.tail_probability(trust), 1e-4, 1.0)
            evidence = -np.log(tail) * conf  # non-negative: bigger = more anomalous
            labels_in_sample = positive[pick]
            weights = np.full(len(names), 1.0 / len(names))
            if labels_in_sample.any() and not labels_in_sample.all():  # a one-class sample keeps equal weights
                model = LogisticRegression(C=1.0, max_iter=1000).fit(evidence[pick], labels_in_sample.astype(int))
                fitted = np.clip(model.coef_[0], 0.0, None)
                weights = fitted / fitted.sum() if fitted.sum() > 0 else weights
            out[key][variant + "_labelled_positives"] = int(labels_in_sample.sum())
            score = evidence @ weights
            threshold = float(np.quantile(score[pick & ~positive], 1.0 - target_fpr))
            risk = np.where(score > 0, score, 0.0) + np.where(rest["hard_gated"].to_numpy(bool) & (variant == "full_m1_to_m5"), score.max() + 1.0, 0.0)
            out[key][variant] = {**_report(risk, labels, sim, threshold), "weights": {n: round(float(w), 4) for n, w in zip(names, weights)}}
    return out
