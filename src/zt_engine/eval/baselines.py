"""Same-protocol top-venue baseline suite for CERT r5.2 (strictly causal, 100% unsupervised).

Every baseline consumes the *exact* same train/val/test temporal splits, 200 unseen cold-start
users, zero-cheat-word causal context, and val-calibrated 1% FPR operating threshold as T01:

1. ``IsolationForest`` — classical unsupervised tabular benchmark (ISFL-AE Table VII).
2. ``GIDS-Lite`` (ACM CCS'26) — encoder-free statistical entity-edge anomaly scorer.
3. ``DeepLog`` (CCS'17 / LAN Table II) — unidirectional 2-layer LSTM autoregressive predictor.
4. ``ISFL-AE`` (IEEE TIFS'26) — 2-stage shared 128-64-32 encoder + per-user dedicated decoders
   (falls back to Stage-1 shared decoder on unseen cold-start users, matching Section V of paper).
5. ``LAN-Unsup`` (IEEE TIFS'24, causal unsupervised adaptation) — unidirectional LSTM sequence
   encoder + top-k=10 adaptive neighbor graph aggregation over a training activity context bank.
"""

from __future__ import annotations

import gc
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest

from zt_engine.eval.metrics import (
    calibrate_threshold,
    compute_industrial_false_block_rates,
    compute_low_fpr_metrics,
    compute_pre_exfil_lead_time,
    operating_point_metrics,
)
from zt_engine.models.base import labeled_benign_mask
from zt_engine.models.features import FeatureSpec, ROLE_INDEX, encode_m3, fit_feature_spec
from zt_engine.models.m3_behavior import (
    BATCH_ROWS,
    BATCH_ROWS_CUDA,
    CROP_LENGTH,
    EMBEDDING_SIZES,
    HEADS,
    HEAD_WEIGHTS,
    head_nll,
    resolve_device,
)
from zt_engine.pipeline import PreparedData, per_scenario_recall
from zt_engine.schema import M3_NUMERIC_COLUMNS, RoleTier

ALL_BASELINES: tuple[str, ...] = (
    "raw_if",
    "isolation_forest",
    "role_if",
    "gids_lite",
    "deeplog",
    "isfl_ae",
    "role_ae",
    "lan_unsup",
)
COUNTERFACTUAL_GATE_TARGETS: tuple[str, ...] = (
    "isolation_forest",
    "role_if",
    "isfl_ae",
    "role_ae",
)
ENCODER_ROWS = 500_000  # rows of the IF / ISFL-AE tabular matrix built at a time

BASELINE_DISPLAY_NAMES: dict[str, str] = {
    "raw_if": "Raw-Feature IF (No Org Priors)",
    "isolation_forest": "IsolationForest (Aligned Tabular)",
    "role_if": "Role-Bucketed IF (Occam's Razor)",
    "gids_lite": "GIDS-Lite (ACM CCS'26)",
    "deeplog": "DeepLog (CCS'17 / LAN Table II)",
    "isfl_ae": "ISFL-AE (IEEE TIFS'26)",
    "role_ae": "Role-Calibrated AE (Role Dec + Val MAD)",
    "lan_unsup": "LAN-Unsup (IEEE TIFS'24)",
    "isolation_forest_plus_gates": "IsolationForest + Auto-Admitted Gates",
    "role_if_plus_gates": "Role-Bucketed IF + Auto-Admitted Gates",
    "isfl_ae_plus_gates": "ISFL-AE + Auto-Admitted Gates",
    "role_ae_plus_gates": "Role-Calibrated AE + Auto-Admitted Gates",
    "rcad_ml": "**RCAD-ML (Ours, Pure Learning Layer)**",
}


# ---------------------------------------------------------------------------
# Unified strictly-causal tabular feature matrix (train-fitted only)
# ---------------------------------------------------------------------------
class CausalTabularEncoder:
    """Standardized strictly-causal tabular event matrix shared by IF and ISFL-AE.

    Uses zero attack labels, zero cheat words, and fits vocabularies/mean/std on `train` only.
    Exposes all five zero-trust dimensions (identity, device/USB, action, permission, context)
    so tabular/AE baselines receive full fair signal parity with T01.
    """

    def __init__(self) -> None:
        self.actions: list[str] = []
        self.roles: list[str] = []
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame) -> CausalTabularEncoder:
        self.actions = sorted(set(train_df["action_canonical"].astype(str)))
        self.roles = sorted(set(train_df["subject_role_tier"].astype(str)))
        raw = self._raw_matrix(train_df)
        self.mean = raw.mean(axis=0).astype(np.float32)
        std = raw.std(axis=0).astype(np.float32)
        self.std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """The standardized matrix, filled block by block: the result is the only full-size array
        (the whole-frame version of these four expressions held four of them at 7.1M rows)."""
        assert self.mean is not None and self.std is not None
        out = np.empty((len(df), len(self.mean)), dtype=np.float32)
        for start in range(0, len(df), ENCODER_ROWS):
            block = self._raw_matrix(df.iloc[start : start + ENCODER_ROWS])
            np.subtract(block, self.mean, out=block)
            np.divide(block, self.std, out=block)
            np.nan_to_num(block, copy=False, nan=0.0, posinf=10.0, neginf=-10.0)
            np.clip(block, -10.0, 10.0, out=block)
            out[start : start + len(block)] = block
        return out

    def _raw_matrix(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        hour = df["hour_of_day"].to_numpy(dtype=np.float32)
        hc = np.clip(df["host_class"].fillna(0).to_numpy(dtype=np.int64), 0, 4)
        usb_mounted = df["usb_mounted"].to_numpy(dtype=np.float32) if "usb_mounted" in df else np.zeros(n, dtype=np.float32)
        usb24 = df["recent_usb_count_24h"].to_numpy(dtype=np.float32) if "recent_usb_count_24h" in df else np.zeros(n, dtype=np.float32)
        usb7d = df["recent_usb_count_7d"].to_numpy(dtype=np.float32) if "recent_usb_count_7d" in df else np.zeros(n, dtype=np.float32)
        ldap_active = df["subject_ldap_active"].to_numpy(dtype=np.float32) if "subject_ldap_active" in df else np.ones(n, dtype=np.float32)
        sess_mismatch = (
            df["session_user_mismatch"].fillna(False).to_numpy(dtype=np.float32)
            if "session_user_mismatch" in df
            else np.zeros(n, dtype=np.float32)
        )
        cum_share = (
            df["host_user_cum_share"].fillna(0.0).to_numpy(dtype=np.float32)
            if "host_user_cum_share" in df
            else np.zeros(n, dtype=np.float32)
        )
        ldap_streak = (
            df["ldap_absent_streak"].fillna(0.0).to_numpy(dtype=np.float32)
            if "ldap_absent_streak" in df
            else np.zeros(n, dtype=np.float32)
        )
        rem_exe = (
            df["removable_exe_write"].fillna(False).to_numpy(dtype=np.float32)
            if "removable_exe_write" in df
            else np.zeros(n, dtype=np.float32)
        )

        cols: list[np.ndarray] = [
            np.sin(2.0 * np.pi * hour / 24.0),
            np.cos(2.0 * np.pi * hour / 24.0),
            df["is_off_hours"].to_numpy(dtype=np.float32),
            df["is_weekend"].to_numpy(dtype=np.float32),
            (hc == 1).astype(np.float32),
            (hc == 2).astype(np.float32),
            (hc == 3).astype(np.float32),
            (hc == 4).astype(np.float32),
            df["is_sup_host"].to_numpy(dtype=np.float32),
            df["cross_domain_flag"].to_numpy(dtype=np.float32),
            df["exfil_channel_flag"].to_numpy(dtype=np.float32),
            (np.clip(df["asset_sensitivity"].fillna(3).to_numpy(dtype=np.float32), 1.0, 3.0) - 1.0) / 2.0,
            df["log_time_gap"].to_numpy(dtype=np.float32),
            np.log1p(np.maximum(df["recent_cross_host_count"].to_numpy(dtype=np.float32), 0.0)),
            usb_mounted,
            np.log1p(np.maximum(usb24, 0.0)),
            np.log1p(np.maximum(usb7d, 0.0)),
            1.0 - ldap_active,
            sess_mismatch,
            cum_share,
            np.log1p(np.maximum(ldap_streak, 0.0)),
            rem_exe,
        ]
        act_arr = df["action_canonical"].astype(str).to_numpy()
        for act in self.actions:
            cols.append((act_arr == act).astype(np.float32))
        role_arr = df["subject_role_tier"].astype(str).to_numpy()
        for role in self.roles:
            cols.append((role_arr == role).astype(np.float32))
        matrix = np.column_stack(cols)
        return matrix if matrix.dtype == np.float32 else matrix.astype(np.float32)


class RawTabularEncoder:
    """Raw basic event/time/USB tabular encoder WITHOUT organizational priors (for Raw-Feature IF).

    Excludes role, host ownership/class, supervisor topology, cross-domain, LDAP roster,
    session mismatch, and asset sensitivity so the contribution of organizational priors can be
    quantified cleanly against the fully aligned `CausalTabularEncoder`.
    """

    def __init__(self) -> None:
        self.actions: list[str] = []
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame) -> RawTabularEncoder:
        self.actions = sorted(set(train_df["action_canonical"].astype(str)))
        raw = self._raw_matrix(train_df)
        self.mean = raw.mean(axis=0).astype(np.float32)
        std = raw.std(axis=0).astype(np.float32)
        self.std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        out = np.empty((len(df), len(self.mean)), dtype=np.float32)
        for start in range(0, len(df), ENCODER_ROWS):
            block = self._raw_matrix(df.iloc[start : start + ENCODER_ROWS])
            np.subtract(block, self.mean, out=block)
            np.divide(block, self.std, out=block)
            np.nan_to_num(block, copy=False, nan=0.0, posinf=10.0, neginf=-10.0)
            np.clip(block, -10.0, 10.0, out=block)
            out[start : start + len(block)] = block
        return out

    def _raw_matrix(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        hour = df["hour_of_day"].to_numpy(dtype=np.float32)
        usb_mounted = df["usb_mounted"].to_numpy(dtype=np.float32) if "usb_mounted" in df else np.zeros(n, dtype=np.float32)
        usb24 = df["recent_usb_count_24h"].to_numpy(dtype=np.float32) if "recent_usb_count_24h" in df else np.zeros(n, dtype=np.float32)
        usb7d = df["recent_usb_count_7d"].to_numpy(dtype=np.float32) if "recent_usb_count_7d" in df else np.zeros(n, dtype=np.float32)
        rem_exe = (
            df["removable_exe_write"].fillna(False).to_numpy(dtype=np.float32)
            if "removable_exe_write" in df
            else np.zeros(n, dtype=np.float32)
        )
        cols: list[np.ndarray] = [
            np.sin(2.0 * np.pi * hour / 24.0),
            np.cos(2.0 * np.pi * hour / 24.0),
            df["is_off_hours"].to_numpy(dtype=np.float32),
            df["is_weekend"].to_numpy(dtype=np.float32),
            df["exfil_channel_flag"].to_numpy(dtype=np.float32),
            df["log_time_gap"].to_numpy(dtype=np.float32),
            usb_mounted,
            np.log1p(np.maximum(usb24, 0.0)),
            np.log1p(np.maximum(usb7d, 0.0)),
            rem_exe,
        ]
        act_arr = df["action_canonical"].astype(str).to_numpy()
        for act in self.actions:
            cols.append((act_arr == act).astype(np.float32))
        matrix = np.column_stack(cols)
        return matrix if matrix.dtype == np.float32 else matrix.astype(np.float32)


# ---------------------------------------------------------------------------
# Baseline 1: IsolationForest (Classical Unsupervised Benchmark)
# ---------------------------------------------------------------------------
@dataclass
class IsolationForestFit:
    """The fitted IsolationForest of `run_isolation_forest`, kept so that another test stream can be scored by it."""

    model: IsolationForest

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestFit":
        with Path(path).open("rb") as handle:
            fit = pickle.load(handle)
        assert isinstance(fit, cls)
        return fit

    def score(self, x_all: np.ndarray) -> np.ndarray:
        """Chunked scoring keeps memory bounded on 3.5M rows (the per-row result does not depend on the chunking)."""
        risk = np.empty(len(x_all), dtype=np.float64)
        chunk = 250_000
        for start in range(0, len(x_all), chunk):
            end = min(start + chunk, len(x_all))
            risk[start:end] = -self.model.score_samples(x_all[start:end])
        return risk


def run_isolation_forest(
    prepared: PreparedData,
    x_all: np.ndarray,
    *,
    seed: int = 42,
    max_fit_rows: int = 120_000,
    n_estimators: int = 128,
    max_samples: int = 60_000,
    return_fit: bool = False,
) -> tuple[np.ndarray, float, float] | tuple[np.ndarray, float, float, IsolationForestFit]:
    """Fit IsolationForest on train rows; return (risk_all, fit_s, score_s[, fit])."""
    train_idx = prepared.splits.train.index.to_numpy()
    rng = np.random.RandomState(seed)
    if len(train_idx) > max_fit_rows:
        fit_idx = rng.choice(train_idx, size=max_fit_rows, replace=False)
    else:
        fit_idx = train_idx
    n_jobs = -1 if len(x_all) > 50_000 else 1
    t0 = time.perf_counter()
    model = IsolationForest(
        n_estimators=int(n_estimators),
        max_samples=min(int(max_samples), len(fit_idx)),
        random_state=seed,
        n_jobs=n_jobs,
    )
    model.fit(x_all[fit_idx])
    fit_s = time.perf_counter() - t0

    fit = IsolationForestFit(model)
    t1 = time.perf_counter()
    risk = fit.score(x_all)
    score_s = time.perf_counter() - t1
    return (risk, fit_s, score_s, fit) if return_fit else (risk, fit_s, score_s)


def run_raw_if(
    prepared: PreparedData,
    *,
    seed: int = 42,
    max_fit_rows: int = 120_000,
    n_estimators: int = 128,
    max_samples: int = 60_000,
) -> tuple[np.ndarray, float, float]:
    """Raw-Feature IF baseline without organizational priors (uses `RawTabularEncoder`)."""
    t0 = time.perf_counter()
    enc = RawTabularEncoder().fit(prepared.splits.train)
    x_raw = enc.transform(prepared.ctx)
    enc_s = time.perf_counter() - t0
    risk, fit_s, score_s = run_isolation_forest(
        prepared,
        x_raw,
        seed=seed,
        max_fit_rows=max_fit_rows,
        n_estimators=n_estimators,
        max_samples=max_samples,
    )
    return risk, fit_s + enc_s, score_s


# ---------------------------------------------------------------------------
# Strong Baseline 1: Role-Bucketed IF (Occam's Razor — ITAdmin/Non-Admin + per-role left-tail)
# ---------------------------------------------------------------------------
@dataclass
class RoleBucketedIFFit:
    """Role-bucketed IsolationForest (`ITAdmin` vs `Non-Admin`) with per-role left-tail calibration."""

    models: dict[str, IsolationForest]
    shared_bucket: bool
    role_tails: dict[str, np.ndarray]  # role -> sorted train score_samples
    bucket_tails: dict[str, np.ndarray]  # bucket -> sorted train score_samples

    def score(self, x_all: np.ndarray, roles_all: np.ndarray) -> np.ndarray:
        n = len(x_all)
        raw_scores = np.empty(n, dtype=np.float64)
        roles = np.asarray(roles_all, dtype=object)
        admin_mask = roles == RoleTier.IT_ADMIN.value
        chunk = 250_000

        def _score_subset(model: IsolationForest, idx: np.ndarray) -> None:
            for s in range(0, len(idx), chunk):
                part = idx[s : s + chunk]
                raw_scores[part] = model.score_samples(x_all[part])

        if self.shared_bucket:
            _score_subset(self.models["Non-Admin"], np.arange(n, dtype=np.int64))
        else:
            adm_idx = np.flatnonzero(admin_mask)
            non_idx = np.flatnonzero(~admin_mask)
            if len(adm_idx):
                _score_subset(self.models["ITAdmin"], adm_idx)
            if len(non_idx):
                _score_subset(self.models["Non-Admin"], non_idx)

        risk = np.empty(n, dtype=np.float64)
        for role in np.unique(roles):
            mask = roles == role
            bname = "ITAdmin" if (not self.shared_bucket and str(role) == RoleTier.IT_ADMIN.value) else "Non-Admin"
            ref = self.role_tails.get(str(role), self.bucket_tails[bname])
            ranks = np.searchsorted(ref, raw_scores[mask], side="right").astype(np.float64)
            q = np.clip(ranks / max(len(ref), 1), 1e-4, 1.0)
            risk[mask] = -np.log10(q)
        return risk


def run_role_if(
    prepared: PreparedData,
    x_all: np.ndarray,
    *,
    seed: int = 42,
    n_estimators: int = 128,
    max_samples: int = 16_384,
    max_fit_rows: int = 120_000,
    min_itadmin_rows: int = 200,
    min_role_ref_rows: int = 64,
    return_fit: bool = False,
) -> tuple[np.ndarray, float, float] | tuple[np.ndarray, float, float, RoleBucketedIFFit]:
    """Role-Bucketed IF on aligned tabular features (no M3 state, no M1-M5, no session risk)."""
    train_idx = prepared.splits.train.index.to_numpy()
    roles_all = prepared.ctx["subject_role_tier"].astype(str).to_numpy(dtype=object)
    roles_tr = roles_all[train_idx]
    admin_tr = roles_tr == RoleTier.IT_ADMIN.value
    shared_bucket = int(admin_tr.sum()) < min_itadmin_rows
    n_jobs = -1 if len(x_all) > 50_000 else 1
    rng = np.random.RandomState(seed)

    t0 = time.perf_counter()
    plans: list[tuple[str, np.ndarray]] = (
        [("Non-Admin", train_idx)]
        if shared_bucket
        else [("Non-Admin", train_idx[~admin_tr]), ("ITAdmin", train_idx[admin_tr])]
    )
    models: dict[str, IsolationForest] = {}
    bucket_tails: dict[str, np.ndarray] = {}
    role_tails: dict[str, np.ndarray] = {}
    for b_idx, (bname, b_rows) in enumerate(plans):
        fit_rows = rng.choice(b_rows, size=max_fit_rows, replace=False) if len(b_rows) > max_fit_rows else b_rows
        model = IsolationForest(
            n_estimators=int(n_estimators),
            max_samples=min(int(max_samples), len(fit_rows)),
            random_state=seed + b_idx * 17,
            n_jobs=n_jobs,
        )
        model.fit(x_all[fit_rows])
        models[bname] = model
        ref_rows = rng.choice(b_rows, size=min(len(b_rows), 50_000), replace=False) if len(b_rows) > 50_000 else b_rows
        ref_scores = model.score_samples(x_all[ref_rows])
        bucket_tails[bname] = np.sort(ref_scores.astype(np.float64))
        ref_roles = roles_all[ref_rows]
        for rname in np.unique(ref_roles):
            r_scores = ref_scores[ref_roles == rname]
            if len(r_scores) >= min_role_ref_rows:
                role_tails[str(rname)] = np.sort(r_scores.astype(np.float64))
    fit_s = time.perf_counter() - t0

    fit = RoleBucketedIFFit(
        models=models, shared_bucket=shared_bucket, role_tails=role_tails, bucket_tails=bucket_tails
    )
    t1 = time.perf_counter()
    risk = fit.score(x_all, roles_all)
    score_s = time.perf_counter() - t1
    return (risk, fit_s, score_s, fit) if return_fit else (risk, fit_s, score_s)


# ---------------------------------------------------------------------------
# Baseline 2: GIDS-Lite (ACM CCS'26 — Encoder-Free Statistical Graph Features)
# ---------------------------------------------------------------------------
def run_gids_lite(
    prepared: PreparedData,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, float, float]:
    """Encoder-free statistical entity-edge novelty & burst detector (GIDS-Lite philosophy).

    Vectorized NumPy implementation: fits strictly on `train` (entity-edge empirical distributions
    + per-user burst statistics), then scores every event with a zero-encoder standardized L2
    tail-surprise norm in sub-millisecond amortized time.
    """
    del seed
    ctx = prepared.ctx
    train_idx = prepared.splits.train.index.to_numpy()
    n_all = len(ctx)
    n_tr = float(len(train_idx))

    t0 = time.perf_counter()
    # Integer entity codes (purely bijective string->int indexing; all statistics fit on train_idx only).
    u_code, _ = pd.factorize(ctx["subject_id"].astype(str), sort=False)
    h_code, _ = pd.factorize(ctx["host_id"].astype(str), sort=False)
    a_code, _ = pd.factorize(ctx["action_canonical"].astype(str), sort=False)
    ast_code, _ = pd.factorize(ctx["asset_id"].astype(str), sort=False)
    r_code, _ = pd.factorize(ctx["subject_role_tier"].astype(str), sort=False)
    hw_code = ctx["hour_of_day"].to_numpy(dtype=np.int64) * 2 + ctx["is_weekend"].to_numpy(dtype=np.int64)
    u_code = u_code.astype(np.int64)
    h_code = h_code.astype(np.int64)
    a_code = a_code.astype(np.int64)
    ast_code = ast_code.astype(np.int64)
    r_code = r_code.astype(np.int64)
    n_r = int(r_code.max()) + 1

    def _fit_cond_surprise(
        p_all: np.ndarray, c_all: np.ndarray, g_all: np.ndarray
    ) -> dict[str, Any]:
        n_p = int(p_all.max()) + 1
        n_c = int(c_all.max()) + 1
        n_g = int(g_all.max()) + 1
        p_tr, c_tr, g_tr = p_all[train_idx], c_all[train_idx], g_all[train_idx]
        p_cnt = np.bincount(p_tr, minlength=n_p).astype(np.float64)
        c_cnt = np.bincount(c_tr, minlength=n_c).astype(np.float64)
        g_cnt = np.bincount(g_tr, minlength=n_g).astype(np.float64)
        v_child = float(max(int((c_cnt > 0).sum()), 1))
        keys_tr = p_tr * n_c + c_tr
        u_keys, u_cnts = np.unique(keys_tr, return_counts=True)

        # Role-level empirical conditional distribution P(child | group) and mean events per seen parent
        # inside each group, so unseen cold-start parents sit on the exact same denominator scale as seen ones.
        g_keys_tr = g_tr * n_c + c_tr
        g_keys, g_pair_cnts = np.unique(g_keys_tr, return_counts=True)
        # Distinct seen (group, parent) pairs in train -> average train events per seen parent in group.
        gp_keys = np.unique(g_tr * n_p + p_tr)
        gp_groups = gp_keys // n_p
        parents_per_g = np.bincount(gp_groups, minlength=n_g).astype(np.float64)
        global_mean_p = float(p_cnt[p_cnt > 0].mean()) if (p_cnt > 0).any() else 1.0
        mean_p_by_g = np.where(parents_per_g > 0.0, g_cnt / np.maximum(parents_per_g, 1.0), global_mean_p)
        # Average seen-parent probability per group (neutral prior when BOTH parent and child are
        # unobserved in train, e.g. a cold-start user on their own brand-new workstation).
        tr_pos = np.searchsorted(u_keys, keys_tr)
        tr_pair = u_cnts[tr_pos].astype(np.float64)
        tr_prob = (tr_pair + 1.0) / (p_cnt[p_tr] + v_child)
        g_prob_sum = np.bincount(g_tr, weights=tr_prob, minlength=n_g)
        global_mean_prob = float(tr_prob.mean()) if len(tr_prob) else (1.0 / max(v_child, 1.0))
        mean_prob_by_g = np.where(g_cnt > 0.0, g_prob_sum / np.maximum(g_cnt, 1.0), global_mean_prob)
        return {
            "p_cnt": p_cnt,
            "c_cnt": c_cnt,
            "g_cnt": g_cnt,
            "u_keys": u_keys,
            "u_cnts": u_cnts.astype(np.float64),
            "g_keys": g_keys,
            "g_pair_cnts": g_pair_cnts.astype(np.float64),
            "mean_p_by_g": mean_p_by_g,
            "mean_prob_by_g": mean_prob_by_g,
            "n_c": n_c,
            "v_child": v_child,
        }

    def _score_cond_surprise(
        p_all: np.ndarray,
        c_all: np.ndarray,
        g_all: np.ndarray,
        model: dict[str, Any],
        rows: np.ndarray | None = None,
    ) -> np.ndarray:
        p_cnt, c_cnt, g_cnt = model["p_cnt"], model["c_cnt"], model["g_cnt"]
        u_keys, u_cnts = model["u_keys"], model["u_cnts"]
        g_keys, g_pair_cnts = model["g_keys"], model["g_pair_cnts"]
        mean_p_by_g, mean_prob_by_g = model["mean_p_by_g"], model["mean_prob_by_g"]
        n_c, v_child = model["n_c"], model["v_child"]

        p = p_all if rows is None else p_all[rows]
        c = c_all if rows is None else c_all[rows]
        g = g_all if rows is None else g_all[rows]
        keys = p * n_c + c
        pos = np.searchsorted(u_keys, keys)
        hit = (pos < len(u_keys)) & (u_keys[np.minimum(pos, max(len(u_keys) - 1, 0))] == keys)
        pair_cnt = np.where(hit, u_cnts[np.minimum(pos, max(len(u_cnts) - 1, 0))], 0.0)
        pc = p_cnt[p]
        cc = c_cnt[c]
        seen_parent = pc > 0.0

        # Unseen cold-start parent fallback:
        # - For known children (cc > 0): role empirical conditional P(child | role) smoothed by role mean parent count.
        # - For unseen parent + unseen child (e.g. cold-start user on their own new host): neutral role-mean probability.
        gkeys = g * n_c + c
        gpos = np.searchsorted(g_keys, gkeys)
        ghit = (gpos < len(g_keys)) & (g_keys[np.minimum(gpos, max(len(g_keys) - 1, 0))] == gkeys)
        gpair = np.where(ghit, g_pair_cnts[np.minimum(gpos, max(len(g_pair_cnts) - 1, 0))], 0.0)
        gc_val = g_cnt[g]
        p_emp_g = np.where(gc_val > 0.0, gpair / np.maximum(gc_val, 1.0), cc / max(n_tr, 1.0))
        eff_n = mean_p_by_g[g]
        role_cond_prob = (eff_n * p_emp_g + 1.0) / (eff_n + v_child)
        fallback_prob = np.where(cc > 0.0, role_cond_prob, mean_prob_by_g[g])
        seen_prob = (pair_cnt + 1.0) / (pc + v_child)
        prob = np.where(seen_parent, seen_prob, fallback_prob)
        return (-np.log(np.maximum(prob, 1e-12))).astype(np.float32)

    # Pure CCS'26 GIDS-Lite entity-edge frequency statistics (role-calibrated cold-start fallback).
    m_uh = _fit_cond_surprise(u_code, h_code, r_code)
    m_ua = _fit_cond_surprise(u_code, a_code, r_code)
    m_uast = _fit_cond_surprise(u_code, ast_code, r_code)
    m_ha = _fit_cond_surprise(h_code, a_code, r_code)
    m_uhw = _fit_cond_surprise(u_code, hw_code, r_code)

    # Per-user USB 7d & cross-host burst baseline (train only; unseen users fall back to role moments).
    n_u = int(u_code.max()) + 1
    usb7_all = ctx["recent_usb_count_7d"].to_numpy(dtype=np.float64) if "recent_usb_count_7d" in ctx else np.zeros(n_all)
    xh_all = ctx["recent_cross_host_count"].to_numpy(dtype=np.float64)
    u_tr = u_code[train_idx]
    r_tr = r_code[train_idx]
    u_cnt = np.bincount(u_tr, minlength=n_u).astype(np.float64)
    r_cnt = np.bincount(r_tr, minlength=n_r).astype(np.float64)
    u_role = np.zeros(n_u, dtype=np.int64)
    u_role[u_code] = r_code

    def _per_user_moments(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_tr = vals[train_idx]
        g_mu = float(v_tr.mean())
        g_sd = max(float(v_tr.std()), 1.0)
        rs1 = np.bincount(r_tr, weights=v_tr, minlength=n_r)
        rs2 = np.bincount(r_tr, weights=v_tr * v_tr, minlength=n_r)
        r_seen = r_cnt > 0.0
        r_mu = np.where(r_seen, rs1 / np.maximum(r_cnt, 1.0), g_mu)
        r_var = np.where(r_seen, np.maximum(rs2 / np.maximum(r_cnt, 1.0) - r_mu * r_mu, 0.0), g_sd * g_sd)
        r_sd = np.maximum(np.sqrt(r_var), 1.0)

        s1 = np.bincount(u_tr, weights=v_tr, minlength=n_u)
        s2 = np.bincount(u_tr, weights=v_tr * v_tr, minlength=n_u)
        seen = u_cnt > 0.0
        mu = np.where(seen, s1 / np.maximum(u_cnt, 1.0), r_mu[u_role])
        var = np.where(seen, np.maximum(s2 / np.maximum(u_cnt, 1.0) - mu * mu, 0.0), r_sd[u_role] ** 2)
        sd = np.maximum(np.sqrt(var), 1.0)
        return mu, sd

    usb_mu, usb_sd = _per_user_moments(usb7_all)
    xh_mu, xh_sd = _per_user_moments(xh_all)

    def _assemble(rows: np.ndarray | None = None) -> np.ndarray:
        idx = slice(None) if rows is None else rows
        u = u_code[idx]
        return np.column_stack([
            _score_cond_surprise(u_code, h_code, r_code, m_uh, rows),
            _score_cond_surprise(u_code, a_code, r_code, m_ua, rows),
            _score_cond_surprise(u_code, ast_code, r_code, m_uast, rows),
            _score_cond_surprise(h_code, a_code, r_code, m_ha, rows),
            _score_cond_surprise(u_code, hw_code, r_code, m_uhw, rows),
            ((usb7_all[idx] - usb_mu[u]) / usb_sd[u]).astype(np.float32),
            ((xh_all[idx] - xh_mu[u]) / xh_sd[u]).astype(np.float32),
        ])

    tr_feats = _assemble(train_idx)
    mu = tr_feats.mean(axis=0)
    sd = np.where(tr_feats.std(axis=0) < 1e-6, 1.0, tr_feats.std(axis=0))
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_feats = _assemble(None)
    z = np.clip((all_feats - mu) / sd, 0.0, 10.0)
    risk = np.sqrt((z * z).mean(axis=1)).astype(np.float64)
    score_s = time.perf_counter() - t1
    return risk, fit_s, score_s


# ---------------------------------------------------------------------------
# Baseline 4: ISFL-AE (IEEE TIFS 2026) — Shared 128-64-32 Encoder + Per-User Decoders
# ---------------------------------------------------------------------------
class _Stage1AE(nn.Module):
    """Exact 128-64-32 encoder / 64-128 decoder bottleneck from ISFL-AE (TIFS 2026, Table III)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, in_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), z


class _BatchedPerUserDecoders(nn.Module):
    """Stage-2 insider-specific decoders trained in parallel via batched matmul (1 decoder / user)."""

    def __init__(self, n_users: int, latent_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        # Compact 32 -> 32 -> D per-user decoder (~11 MB VRAM for 2,000 users).
        self.w1 = nn.Parameter(torch.empty(n_users, latent_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(n_users, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(n_users, hidden_dim, out_dim))
        self.b2 = nn.Parameter(torch.zeros(n_users, out_dim))
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)

    def init_from_shared(self, shared: nn.Sequential) -> None:
        with torch.no_grad():
            self.w1.copy_(shared[0].weight.T.unsqueeze(0).expand_as(self.w1))
            self.b1.copy_(shared[0].bias.unsqueeze(0).expand_as(self.b1))
            self.w2.copy_(shared[2].weight.T.unsqueeze(0).expand_as(self.w2))
            self.b2.copy_(shared[2].bias.unsqueeze(0).expand_as(self.b2))

    def forward(self, z: torch.Tensor, user_idx: torch.Tensor) -> torch.Tensor:
        w1 = self.w1[user_idx]
        b1 = self.b1[user_idx]
        w2 = self.w2[user_idx]
        b2 = self.b2[user_idx]
        h = F.relu(torch.bmm(z.unsqueeze(1), w1).squeeze(1) + b1)
        return torch.bmm(h.unsqueeze(1), w2).squeeze(1) + b2


def _label_codes(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(code per row, labels) of a categorical or string column, without materializing a label per row."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        return values.cat.codes.to_numpy(), np.asarray(values.cat.categories, dtype=object)
    codes, labels = pd.factorize(values.astype(str))
    return codes.astype(np.int64), labels.astype(object)


@dataclass
class IsflAeFit:
    """What the two-stage ISFL-AE keeps after training: the shared auto-encoder, the per-user decoders and the trained users.

    The adversarial suite saves it under its `clean` condition, so that the test-time evasion conditions
    score the same fitted model instead of a fresh (and, being neural, noisy) retrain.
    """

    ae: _Stage1AE
    user_dec: _BatchedPerUserDecoders
    train_users: list[str]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "in_dim": int(self.user_dec.b2.shape[1]), "train_users": [str(user) for user in self.train_users],
                "ae": self.ae.state_dict(), "user_dec": self.user_dec.state_dict(),
            },
            Path(path),
        )

    @classmethod
    def load(cls, path: str | Path, *, device_name: str = "auto") -> "IsflAeFit":
        device = resolve_device(device_name)
        state = torch.load(Path(path), map_location=device, weights_only=False)
        in_dim = int(state["in_dim"])
        ae = _Stage1AE(in_dim).to(device)
        ae.load_state_dict(state["ae"])
        user_dec = _BatchedPerUserDecoders(len(state["train_users"]), 32, 32, in_dim).to(device)
        user_dec.load_state_dict(state["user_dec"])
        ae.eval()
        user_dec.eval()
        return cls(ae=ae, user_dec=user_dec, train_users=[str(user) for user in state["train_users"]])

    def user_ids(self, ctx: pd.DataFrame) -> np.ndarray:
        """Row-wise decoder ids for a context frame: trained users -> their decoder, everybody else -> the shared one."""
        subject_code, subject_label = _label_codes(ctx["subject_id"])
        return _isfl_user_ids(subject_code, subject_label, self.train_users)


def _isfl_user_ids(subject_code: np.ndarray, subject_label: np.ndarray, train_users: list[str]) -> np.ndarray:
    """Row-wise decoder id of an ISFL-AE fit: the trained user's index, -1 for everybody else (the shared decoder)."""
    user_to_id = {user: i for i, user in enumerate(train_users)}
    lookup = np.full(len(subject_label), -1, dtype=np.int64)
    for code, label in enumerate(subject_label):
        if str(label) in user_to_id:
            lookup[code] = user_to_id[str(label)]
    return np.where(subject_code >= 0, lookup[np.clip(subject_code, 0, None)], -1)


def score_isfl_ae(fit: IsflAeFit, x_all: np.ndarray, uid_all: np.ndarray, *, device_name: str = "auto") -> np.ndarray:
    """Reconstruction error of every row: seen users through their dedicated Stage-2 decoder, the rest through the shared one."""
    device = resolve_device(device_name)
    ae, user_dec = fit.ae.to(device).eval(), fit.user_dec.to(device).eval()
    risk = np.empty(len(x_all), dtype=np.float64)
    eval_bs = 16_384 if device.type == "cuda" else 4_096
    with torch.inference_mode():
        for s in range(0, len(x_all), eval_bs):
            e = min(s + eval_bs, len(x_all))
            xb = torch.from_numpy(x_all[s:e]).to(device)
            ub_np = uid_all[s:e]
            zb = ae.encoder(xb)
            recon = ae.decoder(zb)  # fallback for unseen users (uid == -1)
            seen_mask = ub_np >= 0
            if np.any(seen_mask):
                sm = torch.from_numpy(seen_mask).to(device)
                ub_seen = torch.from_numpy(ub_np[seen_mask]).to(device)
                recon[sm] = user_dec(zb[sm], ub_seen)
            err = ((recon - xb) ** 2).mean(dim=-1)
            risk[s:e] = err.cpu().numpy()
    return risk


def run_isfl_ae(
    prepared: PreparedData,
    x_all: np.ndarray,
    *,
    device_name: str = "auto",
    seed: int = 42,
    stage1_epochs: int = 10,
    stage2_epochs: int = 8,
    batch_size: int = 2048,
    return_fit: bool = False,
) -> tuple[np.ndarray, float, float] | tuple[np.ndarray, float, float, IsflAeFit]:
    """Faithful 2-stage ISFL-AE (TIFS 2026): Stage-1 shared 128-64-32 AE + Stage-2 per-user decoders.

    Unseen cold-start users lack a dedicated Stage-2 decoder (as noted in ISFL-AE Sec V) and fall
    back to the Stage-1 shared decoder. With `return_fit` the fitted state is a fourth return value.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(device_name)
    ctx = prepared.ctx
    train_idx = prepared.splits.train.index.to_numpy()
    subject_code, subject_label = _label_codes(ctx["subject_id"])
    train_users = sorted(str(subject_label[c]) for c in np.unique(subject_code[train_idx]) if c >= 0)
    uid_all = _isfl_user_ids(subject_code, subject_label, train_users)
    uid_train = uid_all[train_idx]
    x_train = x_all[train_idx]

    in_dim = x_all.shape[1]
    t0 = time.perf_counter()

    # Stage 1: shared 128-64-32 encoder + decoder.
    ae = _Stage1AE(in_dim).to(device)
    opt1 = torch.optim.Adam(ae.parameters(), lr=2e-3)
    rng = np.random.RandomState(seed)
    # Cap per-epoch steps to keep full 1.96M-row training under ~1.5 min while seeing >1M rows/epoch.
    max_s1_samples = min(len(x_train), 512_000)
    print(f"  [ISFL-AE] Stage 1 (shared 128-64-32 AE, {stage1_epochs} epochs on {device}) ...", flush=True)
    for ep in range(stage1_epochs):
        ae.train()
        perm = rng.choice(len(x_train), size=max_s1_samples, replace=False) if len(x_train) > max_s1_samples else rng.permutation(len(x_train))
        loss_sum, cnt = 0.0, 0
        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(x_train[idx]).to(device)
            recon, _ = ae(xb)
            loss = F.mse_loss(recon, xb)
            opt1.zero_grad()
            loss.backward()
            opt1.step()
            loss_sum += float(loss.detach()) * len(idx)
            cnt += len(idx)
        if ep in (0, stage1_epochs - 1) or (ep + 1) % 5 == 0:
            print(f"    Stage 1 epoch {ep+1}/{stage1_epochs} | mse={loss_sum/max(cnt,1):.4f}", flush=True)

    # Freeze Stage-1 encoder and precompute latent z for train rows.
    ae.eval()
    for p in ae.encoder.parameters():
        p.requires_grad_(False)

    # Warm-start compact 32->32->D shared base decoder for 2 epochs before cloning per user.
    shared_small = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, in_dim)).to(device)
    opt_warm = torch.optim.Adam(shared_small.parameters(), lr=3e-3)
    warm_idx = rng.choice(len(x_train), size=min(len(x_train), 256_000), replace=False)
    for _ in range(2):
        for s in range(0, len(warm_idx), batch_size):
            xb = torch.from_numpy(x_train[warm_idx[s : s + batch_size]]).to(device)
            with torch.no_grad():
                zb = ae.encoder(xb)
            loss = F.mse_loss(shared_small(zb), xb)
            opt_warm.zero_grad()
            loss.backward()
            opt_warm.step()

    # Stage 2: per-user dedicated decoders trained in parallel on GPU.
    user_dec = _BatchedPerUserDecoders(len(train_users), 32, 32, in_dim).to(device)
    user_dec.init_from_shared(shared_small)
    opt2 = torch.optim.Adam(user_dec.parameters(), lr=3e-3)
    max_s2_samples = min(len(x_train), 512_000)
    print(f"  [ISFL-AE] Stage 2 ({len(train_users)} per-user decoders, {stage2_epochs} epochs) ...", flush=True)
    for ep in range(stage2_epochs):
        user_dec.train()
        perm = rng.choice(len(x_train), size=max_s2_samples, replace=False) if len(x_train) > max_s2_samples else rng.permutation(len(x_train))
        loss_sum, cnt = 0.0, 0
        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(x_train[idx]).to(device)
            ub = torch.from_numpy(uid_train[idx]).to(device)
            with torch.no_grad():
                zb = ae.encoder(xb)
            recon = user_dec(zb, ub)
            loss = F.mse_loss(recon, xb)
            opt2.zero_grad()
            loss.backward()
            opt2.step()
            loss_sum += float(loss.detach()) * len(idx)
            cnt += len(idx)
        if ep in (0, stage2_epochs - 1) or (ep + 1) % 4 == 0:
            print(f"    Stage 2 epoch {ep+1}/{stage2_epochs} | mse={loss_sum/max(cnt,1):.4f}", flush=True)
    fit_s = time.perf_counter() - t0

    # Inference: seen users -> dedicated Stage-2 decoder; unseen cold-start -> Stage-1 shared decoder.
    fit = IsflAeFit(ae=ae, user_dec=user_dec, train_users=train_users)
    t1 = time.perf_counter()
    risk = score_isfl_ae(fit, x_all, uid_all, device_name=device_name)
    score_s = time.perf_counter() - t1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (risk, fit_s, score_s, fit) if return_fit else (risk, fit_s, score_s)


# ---------------------------------------------------------------------------
# Strong Baseline 2: Role-Calibrated AE (Shared Encoder + Role-Conditioned Decoder + Val MAD)
# ---------------------------------------------------------------------------
class _RoleConditionedAE(nn.Module):
    """Shared 128-64-32 encoder + role-conditioned decoder (eliminates cold-start decoder mismatch)."""

    def __init__(self, in_dim: int, n_roles: int, *, role_emb_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.role_emb = nn.Embedding(n_roles + 1, role_emb_dim)  # 0 = unseen role
        self.decoder = nn.Sequential(
            nn.Linear(32 + role_emb_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, in_dim),
        )

    def forward(self, x: torch.Tensor, role_idx: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        r = self.role_emb(role_idx)
        return self.decoder(torch.cat([z, r], dim=-1))


@dataclass
class RoleCalibratedAeFit:
    """Fitted Role-Calibrated AE with per-role validation median/MAD residual standardization."""

    net: _RoleConditionedAE
    role_to_idx: dict[str, int]
    role_stats: dict[str, tuple[float, float]]  # role -> (median, mad_sigma)
    global_stats: tuple[float, float]

    def score(self, x_all: np.ndarray, roles_all: np.ndarray, *, device_name: str = "auto") -> np.ndarray:
        device = resolve_device(device_name)
        net = self.net.to(device).eval()
        roles = np.asarray(roles_all, dtype=object)
        r_idx = np.array([self.role_to_idx.get(str(r), 0) for r in roles], dtype=np.int64)
        raw_err = np.empty(len(x_all), dtype=np.float64)
        eval_bs = 16_384 if device.type == "cuda" else 4_096
        with torch.inference_mode():
            for s in range(0, len(x_all), eval_bs):
                e = min(s + eval_bs, len(x_all))
                xb = torch.from_numpy(x_all[s:e]).to(device)
                rb = torch.from_numpy(r_idx[s:e]).to(device)
                recon = net(xb, rb)
                raw_err[s:e] = ((recon - xb) ** 2).mean(dim=-1).cpu().numpy()
        risk = np.empty(len(x_all), dtype=np.float64)
        g_med, g_sd = self.global_stats
        for role in np.unique(roles):
            mask = roles == role
            med, sd = self.role_stats.get(str(role), (g_med, g_sd))
            risk[mask] = (raw_err[mask] - med) / sd
        return risk


def run_role_ae(
    prepared: PreparedData,
    x_all: np.ndarray,
    *,
    device_name: str = "auto",
    seed: int = 42,
    epochs: int = 10,
    batch_size: int = 2048,
    min_role_val_rows: int = 20,
    return_fit: bool = False,
) -> tuple[np.ndarray, float, float] | tuple[np.ndarray, float, float, RoleCalibratedAeFit]:
    """Single shared encoder + role-conditioned decoder + benign-val per-role MAD residual calibration."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(device_name)
    ctx = prepared.ctx
    train_idx = prepared.splits.train.index.to_numpy()
    val_df = prepared.splits.val
    val_idx = val_df.index.to_numpy()

    roles_all = ctx["subject_role_tier"].astype(str).to_numpy(dtype=object)
    train_roles = sorted(set(roles_all[train_idx]))
    role_to_idx = {r: i + 1 for i, r in enumerate(train_roles)}
    r_idx_all = np.array([role_to_idx.get(str(r), 0) for r in roles_all], dtype=np.int64)
    r_idx_tr = r_idx_all[train_idx]
    x_train = x_all[train_idx]

    in_dim = x_all.shape[1]
    t0 = time.perf_counter()
    net = _RoleConditionedAE(in_dim, len(train_roles)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.RandomState(seed)
    max_samples = min(len(x_train), 512_000)
    print(f"  [Role-AE] Training shared-enc/role-dec AE ({epochs} epochs on {device}) ...", flush=True)
    for ep in range(epochs):
        net.train()
        perm = (
            rng.choice(len(x_train), size=max_samples, replace=False)
            if len(x_train) > max_samples
            else rng.permutation(len(x_train))
        )
        loss_sum, cnt = 0.0, 0
        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(x_train[idx]).to(device)
            rb = torch.from_numpy(r_idx_tr[idx]).to(device)
            recon = net(xb, rb)
            loss = F.mse_loss(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
            cnt += len(idx)
        if ep in (0, epochs - 1) or (ep + 1) % 5 == 0:
            print(f"    [Role-AE] epoch {ep + 1}/{epochs} | mse={loss_sum / max(cnt, 1):.4f}", flush=True)

    # Fit per-role benign-val median/MAD standardization (unsupervised residual calibration).
    net.eval()
    val_benign = labeled_benign_mask(val_df)
    cal_idx = val_idx[val_benign] if val_benign.any() else val_idx
    cal_err = np.empty(len(cal_idx), dtype=np.float64)
    eval_bs = 16_384 if device.type == "cuda" else 4_096
    with torch.inference_mode():
        for s in range(0, len(cal_idx), eval_bs):
            e = min(s + eval_bs, len(cal_idx))
            xb = torch.from_numpy(x_all[cal_idx[s:e]]).to(device)
            rb = torch.from_numpy(r_idx_all[cal_idx[s:e]]).to(device)
            recon = net(xb, rb)
            cal_err[s:e] = ((recon - xb) ** 2).mean(dim=-1).cpu().numpy()

    def _robust_loc_scale(vals: np.ndarray) -> tuple[float, float]:
        med = float(np.median(vals))
        mad = 1.4826 * float(np.median(np.abs(vals - med)))
        return med, max(mad, 1e-4)

    global_stats = _robust_loc_scale(cal_err)
    role_stats: dict[str, tuple[float, float]] = {}
    cal_roles = roles_all[cal_idx]
    for rname in np.unique(cal_roles):
        rmask = cal_roles == rname
        if int(rmask.sum()) >= min_role_val_rows:
            role_stats[str(rname)] = _robust_loc_scale(cal_err[rmask])
    fit_s = time.perf_counter() - t0

    fit = RoleCalibratedAeFit(net=net, role_to_idx=role_to_idx, role_stats=role_stats, global_stats=global_stats)
    t1 = time.perf_counter()
    risk = fit.score(x_all, roles_all, device_name=device_name)
    score_s = time.perf_counter() - t1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (risk, fit_s, score_s, fit) if return_fit else (risk, fit_s, score_s)


# ---------------------------------------------------------------------------
# Counterfactual Auto-Admitted Hard Gates Overlay (same unsupervised val budget)
# ---------------------------------------------------------------------------
def compute_auto_admitted_gates(
    prepared: PreparedData,
    *,
    max_benign_val_rate: float = 5e-4,
) -> dict[str, Any]:
    """Fit M1/M2/M4 strictly on `train` and admit hard gates strictly under `max_benign_val_rate` on val."""
    from zt_engine.engine.gates import ALL_HARD_GATES, compute_hard_gates, gate_rank_tier
    from zt_engine.models.m1_identity import IdentityTrustModel
    from zt_engine.models.m2_device import DeviceTrustModel
    from zt_engine.models.m4_permission import PermissionMatchModel

    train_df = prepared.splits.train
    val_df = prepared.splits.val
    ctx = prepared.ctx
    val_idx = val_df.index.to_numpy()

    m1 = IdentityTrustModel().fit(train_df)
    m2 = DeviceTrustModel().fit(train_df)
    m4 = PermissionMatchModel().fit(train_df)

    all_scores = {
        "m1_identity": m1.score_frame(ctx),
        "m2_device": m2.score_frame(ctx),
        "m4_permission": m4.score_frame(ctx),
    }

    def _slice_scores(idx: np.ndarray) -> dict[str, Any]:
        from zt_engine.models.base import FrameScores

        out = {}
        for name, sc in all_scores.items():
            extras = {k: v[idx] for k, v in sc.extras.items() if isinstance(v, np.ndarray) and len(v) == len(ctx)}
            out[name] = FrameScores(
                trust=sc.trust[idx], confidence=sc.confidence[idx], hard_gate=sc.hard_gate[idx], extras=extras
            )
        return out

    val_scores = _slice_scores(val_idx)
    val_reset = val_df.reset_index(drop=True)
    benign_val = labeled_benign_mask(val_reset)
    enabled: list[str] = []
    gate_val_rates: dict[str, float] = {}
    for gate in ALL_HARD_GATES:
        mask = compute_hard_gates(val_reset, val_scores, enabled=(gate,)).mask
        rate = float((mask & benign_val).sum() / max(benign_val.sum(), 1))
        gate_val_rates[gate] = rate
        if rate <= max_benign_val_rate:
            enabled.append(gate)

    gates = compute_hard_gates(ctx, all_scores, enabled=tuple(enabled))
    tier = gate_rank_tier(gates.reason, gate_val_rates)
    return {
        "mask": gates.mask,
        "reason": gates.reason,
        "tier": tier,
        "enabled_gates": enabled,
        "gate_val_rates": gate_val_rates,
    }


def apply_counterfactual_gates(
    risk_all: np.ndarray,
    prepared: PreparedData,
    gate_bundle: dict[str, Any],
) -> np.ndarray:
    """Overlay auto-admitted structural/statistical hard gates onto any baseline's continuous risk.

    Preserves 100% of the baseline's ungated ranking inside tier 0 `[0, 1)` via a val-calibrated
    strictly monotone map (`arctan` over benign-val median/MAD) and places auto-admitted gates into
    tier 1 `[1, 2)` and tier 2 `[2, 3)` identically to RCAD's `risk_rank`.
    """
    risk = np.asarray(risk_all, dtype=np.float64)
    val_df = prepared.splits.val
    val_idx = val_df.index.to_numpy()
    val_benign = labeled_benign_mask(val_df)
    ref = risk[val_idx[val_benign]] if val_benign.any() else risk[val_idx]
    med = float(np.median(ref)) if len(ref) else 0.0
    mad = 1.4826 * float(np.median(np.abs(ref - med))) if len(ref) else 1.0
    scale = max(mad, float(np.std(ref)) if len(ref) else 1.0, 1e-6)
    z = (risk - med) / scale
    u = (0.5 + np.arctan(z / 4.0) / np.pi) * (1.0 - 1e-6)
    return gate_bundle["tier"] + u


# ---------------------------------------------------------------------------
# Sequence helpers shared by DeepLog (CCS'17) & LAN-Unsup (TIFS'24)
# ---------------------------------------------------------------------------
def _encode_sequence_frame(df: pd.DataFrame, spec: FeatureSpec) -> dict[str, np.ndarray]:
    # `encode_m3` reads every column positionally, so the frame index is irrelevant: resetting it
    # would copy the whole frame (several GB for the r6.2 stream) for nothing.
    feats = encode_m3(df, spec)
    feats["target_host"] = np.clip(df["host_class"].fillna(0).to_numpy(dtype=np.int64), 0, 4)
    feats["target_sens"] = np.clip(df["asset_sensitivity"].fillna(3).to_numpy(dtype=np.int64), 1, 3) - 1
    feats["target_binary"] = np.stack(
        [df["exfil_channel_flag"].to_numpy(dtype=np.float32), df["is_off_hours"].to_numpy(dtype=np.float32)],
        axis=1,
    )
    ts = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    order = np.lexsort((ts, df["subject_id"].astype(str).to_numpy()))
    feats["order"] = order
    subjects = df["subject_id"].astype(str).to_numpy()[order]
    change = np.flatnonzero(np.r_[True, subjects[1:] != subjects[:-1]])
    feats["starts"] = np.r_[change, len(order)].astype(np.int64)
    return feats


def _pad_seq_batch(feats: dict[str, np.ndarray], groups: list[np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    length = max(len(g) for g in groups)
    b = len(groups)
    cat = np.zeros((b, length, 6), dtype=np.int64)
    num = np.zeros((b, length, len(M3_NUMERIC_COLUMNS)), dtype=np.float32)
    valid = np.zeros((b, length), dtype=np.float32)
    t_action = np.full((b, length), -1, dtype=np.int64)
    t_host = np.zeros((b, length), dtype=np.int64)
    t_sens = np.zeros((b, length), dtype=np.int64)
    t_binary = np.zeros((b, length, 2), dtype=np.float32)
    for row, idx in enumerate(groups):
        n = len(idx)
        cat[row, :n] = feats["cat"][idx]
        num[row, :n] = feats["num"][idx]
        valid[row, :n] = 1.0
        t_action[row, :n] = feats["target"][idx]
        t_host[row, :n] = feats["target_host"][idx]
        t_sens[row, :n] = feats["target_sens"][idx]
        t_binary[row, :n] = feats["target_binary"][idx]
    to = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    return {
        "cat": to(cat), "num": to(num), "valid": to(valid),
        "t_action": to(t_action), "t_host": to(t_host), "t_sens": to(t_sens), "t_binary": to(t_binary),
    }


def _subject_batches(groups: list[np.ndarray], batch_rows: int) -> list[list[int]]:
    batches: list[list[int]] = []
    for g in sorted(range(len(groups)), key=lambda i: len(groups[i])):
        if batches and (len(batches[-1]) + 1) * len(groups[g]) <= batch_rows:
            batches[-1].append(g)
        else:
            batches.append([g])
    return batches


class _DeepLogNet(nn.Module):
    """Canonical unidirectional 2-layer LSTM autoregressive event predictor (DeepLog)."""

    def __init__(self, n_domains: int, n_assets: int, n_actions: int, *, hidden_dim: int = 32) -> None:
        super().__init__()
        sizes = (len(ROLE_INDEX) + 1, n_domains, n_actions + 1, 4, 6, n_assets)
        self.embeddings = nn.ModuleList([nn.Embedding(s, d) for s, d in zip(sizes, EMBEDDING_SIZES)])
        self.num_proj = nn.Linear(len(M3_NUMERIC_COLUMNS), 8)
        self.in_proj = nn.Linear(sum(EMBEDDING_SIZES) + 8, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, batch_first=True)
        self.init_state = nn.Parameter(torch.zeros(hidden_dim))
        self.head_action = nn.Linear(hidden_dim, n_actions)
        self.head_host = nn.Linear(hidden_dim, 5)
        self.head_sensitivity = nn.Linear(hidden_dim, 3)
        self.head_binary = nn.Linear(hidden_dim, 2)

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        parts = [emb(cat[..., i]) for i, emb in enumerate(self.embeddings)] + [self.num_proj(num)]
        x = torch.tanh(self.in_proj(torch.cat(parts, dim=-1)))
        states, _ = self.lstm(x)
        prev = torch.cat([self.init_state.view(1, 1, -1).expand(x.size(0), 1, -1), states[:, :-1, :]], dim=1)
        out = {
            "action": self.head_action(prev),
            "host_class": self.head_host(prev),
            "asset_sensitivity": self.head_sensitivity(prev),
            "binary": self.head_binary(prev),
        }
        return out, prev


class _LANCausalNet(nn.Module):
    """Causal unsupervised adaptation of LAN (IEEE TIFS 2024): LSTM + top-k Adaptive Neighbor Graph."""

    def __init__(
        self,
        n_domains: int,
        n_assets: int,
        n_actions: int,
        *,
        hidden_dim: int = 32,
        k_neighbors: int = 10,
        bank_size: int = 2048,
    ) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.bank_size = bank_size
        sizes = (len(ROLE_INDEX) + 1, n_domains, n_actions + 1, 4, 6, n_assets)
        self.embeddings = nn.ModuleList([nn.Embedding(s, d) for s, d in zip(sizes, EMBEDDING_SIZES)])
        self.num_proj = nn.Linear(len(M3_NUMERIC_COLUMNS), 8)
        self.in_proj = nn.Linear(sum(EMBEDDING_SIZES) + 8, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.init_state = nn.Parameter(torch.zeros(hidden_dim))
        # Adaptive neighbor graph attention projection over training context memory bank.
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.graph_fuse = nn.Linear(2 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.register_buffer("memory_bank", torch.zeros(bank_size, hidden_dim))
        self.register_buffer("bank_ready", torch.tensor(False))
        self.head_action = nn.Linear(hidden_dim, n_actions)
        self.head_host = nn.Linear(hidden_dim, 5)
        self.head_sensitivity = nn.Linear(hidden_dim, 3)
        self.head_binary = nn.Linear(hidden_dim, 2)

    def encode_context(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        parts = [emb(cat[..., i]) for i, emb in enumerate(self.embeddings)] + [self.num_proj(num)]
        x = torch.tanh(self.in_proj(torch.cat(parts, dim=-1)))
        states, _ = self.lstm(x)
        return torch.cat([self.init_state.view(1, 1, -1).expand(x.size(0), 1, -1), states[:, :-1, :]], dim=1)

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        prev = self.encode_context(cat, num)
        if bool(self.bank_ready.item()):
            b, l, d = prev.shape
            q = F.normalize(self.q_proj(prev).reshape(b * l, d), dim=-1)
            bank_norm = F.normalize(self.memory_bank, dim=-1)
            # Chunked top-k cosine neighbor retrieval to cap peak GPU VRAM on long sequences.
            agg_chunks = []
            chunk = 8192
            bank_v = self.v_proj(self.memory_bank)
            for s in range(0, q.size(0), chunk):
                sim = q[s : s + chunk] @ bank_norm.T  # (c, bank_size)
                top_val, top_idx = torch.topk(sim, k=min(self.k_neighbors, bank_norm.size(0)), dim=-1)
                attn = torch.softmax(top_val * 4.0, dim=-1)  # temperature-scaled neighbor weights
                neigh = bank_v[top_idx]  # (c, k, d)
                agg_chunks.append(torch.sum(attn.unsqueeze(-1) * neigh, dim=1))
            graph_ctx = torch.cat(agg_chunks, dim=0).view(b, l, d)
            fused = self.norm(torch.relu(self.graph_fuse(torch.cat([prev, graph_ctx], dim=-1))) + prev)
        else:
            fused = prev
        out = {
            "action": self.head_action(fused),
            "host_class": self.head_host(fused),
            "asset_sensitivity": self.head_sensitivity(fused),
            "binary": self.head_binary(fused),
        }
        return out, prev


def _train_and_score_sequence_baseline(
    name: str,
    net_builder: Any,
    prepared: PreparedData,
    *,
    device_name: str = "auto",
    seed: int = 42,
    epochs: int = 10,
    batch_size: int = 256,
    samples_per_epoch: int = 38_400,
    lr: float = 1e-3,
    is_lan: bool = False,
) -> tuple[np.ndarray, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(device_name)
    train_df = prepared.splits.train  # used positionally only (see `_encode_sequence_frame`)
    spec = fit_feature_spec(train_df)
    tr_feats = _encode_sequence_frame(train_df, spec)
    tr_groups = [tr_feats["order"][a:b] for a, b in zip(tr_feats["starts"], tr_feats["starts"][1:])]

    net = net_builder(spec).to(device)
    eligible = np.array([(g, pos) for g, idx in enumerate(tr_groups) for pos in range(len(idx))], dtype=np.int64)
    steps = max(1, int(round(samples_per_epoch / max(batch_size, 1))))
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    rng = np.random.RandomState(seed)

    def _refresh_lan_bank() -> None:
        net.eval()
        collected = []
        with torch.no_grad():
            n_pick = min(256, len(tr_groups))
            picks = rng.choice(len(tr_groups), size=n_pick, replace=False)
            rows = []
            for g in picks:
                idx = tr_groups[g]
                start = 0 if len(idx) <= CROP_LENGTH else rng.randint(0, len(idx) - CROP_LENGTH)
                rows.append(idx[start : start + CROP_LENGTH])
            for s in range(0, len(rows), 64):
                batch = _pad_seq_batch(tr_feats, rows[s : s + 64], device)
                ctx_h = net.encode_context(batch["cat"], batch["num"])
                mask = batch["valid"] > 0.5
                collected.append(ctx_h[mask])
        all_h = torch.cat(collected, dim=0)
        if all_h.size(0) >= net.bank_size:
            sel = torch.randperm(all_h.size(0), device=device)[: net.bank_size]
            net.memory_bank.copy_(all_h[sel])
        else:
            reps = (net.bank_size + all_h.size(0) - 1) // all_h.size(0)
            net.memory_bank.copy_(all_h.repeat(reps, 1)[: net.bank_size])
        net.bank_ready.fill_(True)

    t0 = time.perf_counter()
    print(f"  [{name}] Training {epochs} epochs ({steps} steps/ep, device={device}) ...", flush=True)
    for ep in range(epochs):
        if is_lan and ep >= 1:
            _refresh_lan_bank()
        net.train()
        loss_sum = 0.0
        for _ in range(steps):
            rows = []
            for g, pos in eligible[rng.randint(0, len(eligible), size=batch_size)]:
                idx = tr_groups[g]
                start = int(np.clip(pos - rng.randint(0, CROP_LENGTH), 0, max(len(idx) - CROP_LENGTH, 0)))
                rows.append(idx[start : start + CROP_LENGTH])
            batch = _pad_seq_batch(tr_feats, rows, device)
            out, _ = net(batch["cat"], batch["num"])
            target = {
                "action": batch["t_action"], "host_class": batch["t_host"],
                "asset_sensitivity": batch["t_sens"], "binary": batch["t_binary"],
            }
            nll = head_nll(out, target)
            use = batch["valid"]
            total = use.sum().clamp_min(1.0)
            loss = sum((nll[h] * use).sum() / total for h in HEADS)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach())
        scheduler.step()
        if ep in (0, epochs - 1) or (ep + 1) % 3 == 0:
            print(f"    [{name}] epoch {ep+1}/{epochs} | loss={loss_sum/steps:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
    if is_lan:
        _refresh_lan_bank()
    fit_s = time.perf_counter() - t0

    # Score full causal chronological stream per subject.
    t1 = time.perf_counter()
    all_feats = _encode_sequence_frame(prepared.ctx, spec)
    all_groups = [all_feats["order"][a:b] for a, b in zip(all_feats["starts"], all_feats["starts"][1:])]
    batch_rows = BATCH_ROWS_CUDA if device.type == "cuda" else BATCH_ROWS
    batches = _subject_batches(all_groups, batch_rows)
    net.eval()
    raw_nll = np.zeros((len(prepared.ctx), len(HEADS)), dtype=np.float32)
    with torch.inference_mode():
        for b_idx, ids in enumerate(batches):
            chunk = [all_groups[i] for i in ids]
            batch = _pad_seq_batch(all_feats, chunk, device)
            out, _ = net(batch["cat"], batch["num"])
            target = {
                "action": batch["t_action"], "host_class": batch["t_host"],
                "asset_sensitivity": batch["t_sens"], "binary": batch["t_binary"],
            }
            nll = head_nll(out, target)
            stacked = torch.stack([nll[h] for h in HEADS], dim=-1).cpu().numpy()
            for r, idx in enumerate(chunk):
                raw_nll[idx] = stacked[r, : len(idx)]
            if len(batches) >= 20 and ((b_idx + 1) % max(len(batches) // 5, 1) == 0 or b_idx + 1 == len(batches)):
                print(f"    [{name}] scored {b_idx+1}/{len(batches)} subject batches ({time.perf_counter()-t1:.1f}s)", flush=True)

    # Normalize each head by its train 99th percentile (unsupervised) and weight identically to M3.
    tr_idx = prepared.splits.train.index.to_numpy()
    ref = np.maximum(np.percentile(raw_nll[tr_idx], 99.0, axis=0), 1e-6)
    risk = ((raw_nll / ref) @ HEAD_WEIGHTS).astype(np.float64)
    score_s = time.perf_counter() - t1
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return risk, fit_s, score_s


def run_deeplog(
    prepared: PreparedData, *, device_name: str = "auto", seed: int = 42, epochs: int = 10, samples_per_epoch: int = 38_400
) -> tuple[np.ndarray, float, float]:
    return _train_and_score_sequence_baseline(
        "DeepLog",
        lambda spec: _DeepLogNet(spec.n_domains, spec.n_assets, spec.n_actions, hidden_dim=32),
        prepared,
        device_name=device_name,
        seed=seed,
        epochs=epochs,
        samples_per_epoch=samples_per_epoch,
        is_lan=False,
    )


def run_lan_unsup(
    prepared: PreparedData, *, device_name: str = "auto", seed: int = 42, epochs: int = 10, samples_per_epoch: int = 38_400
) -> tuple[np.ndarray, float, float]:
    return _train_and_score_sequence_baseline(
        "LAN-Unsup",
        lambda spec: _LANCausalNet(spec.n_domains, spec.n_assets, spec.n_actions, hidden_dim=32, k_neighbors=10, bank_size=2048),
        prepared,
        device_name=device_name,
        seed=seed,
        epochs=epochs,
        samples_per_epoch=samples_per_epoch,
        is_lan=True,
    )


# ---------------------------------------------------------------------------
# Unified same-protocol evaluator (exact match to T01 evaluate_cert!)
# ---------------------------------------------------------------------------
def evaluate_baseline_risk(
    name: str,
    risk_all: np.ndarray,
    prepared: PreparedData,
    *,
    fit_seconds: float,
    score_seconds: float,
    target_val_fpr: float = 0.01,
) -> dict[str, Any]:
    """Evaluate a baseline's continuous risk vector under the exact T01 CERT r5.2 protocol."""
    splits = prepared.splits
    val_df = splits.val
    test_df = splits.test
    val_idx = val_df.index.to_numpy()
    test_idx = test_df.index.to_numpy()

    val_risk = np.asarray(risk_all[val_idx], dtype=np.float64)
    test_risk = np.asarray(risk_all[test_idx], dtype=np.float64)
    val_benign = labeled_benign_mask(val_df)
    threshold = calibrate_threshold(val_risk[val_benign], target_val_fpr)
    blocked_test = test_risk >= threshold

    y_val = val_df["eval_is_malicious_event"].to_numpy(dtype=bool)
    y_test = test_df["eval_is_malicious_event"].to_numpy(dtype=bool)

    seen_mask = ~test_df["subject_id"].isin(splits.unseen_users).to_numpy()
    unseen_mask = ~seen_mask

    def _slice_eval(y: np.ndarray, r: np.ndarray, blk: np.ndarray) -> dict[str, Any]:
        return {
            **compute_low_fpr_metrics(y, r),
            "blocked_at_operating_point": operating_point_metrics(y, blk.astype(float), 0.5),
        }

    from zt_engine.engine.mock_pep import DecisionAction

    keys = ["eval_scenario_id", "eval_is_malicious_event", "subject_id", "timestamp"]
    if "eval_insider_id" in test_df.columns:  # r6.2 S3: events recorded under a borrowed account
        keys.append("eval_insider_id")
    scored_for_scenario = test_df[keys].copy()
    scored_for_scenario["decision"] = pd.Series(
        [DecisionAction.BLOCK if b else DecisionAction.ALLOW for b in blocked_test],
        index=scored_for_scenario.index,
        dtype=object,
    )

    return {
        "name": name,
        "display_name": BASELINE_DISPLAY_NAMES.get(name, name),
        "threshold_at_val_1pct_fpr": float(threshold),
        "fit_seconds": float(fit_seconds),
        "score_seconds": float(score_seconds),
        "batch_amortized_ms_per_event": float(1000.0 * score_seconds / max(len(risk_all), 1)),
        "val": _slice_eval(y_val, val_risk, val_risk >= threshold),
        "test": _slice_eval(y_test, test_risk, blocked_test),
        "test_seen_users": _slice_eval(y_test[seen_mask], test_risk[seen_mask], blocked_test[seen_mask]),
        "test_unseen_users_cold_start": _slice_eval(y_test[unseen_mask], test_risk[unseen_mask], blocked_test[unseen_mask]),
        "test_false_block_rates": compute_industrial_false_block_rates(test_df, blocked_test),
        "per_scenario": per_scenario_recall(scored_for_scenario),
        "pre_exfiltration_lead_time": compute_pre_exfil_lead_time(test_df, blocked_test),
    }


def extract_t01_rows_from_mvp(
    mvp_metrics: dict[str, Any],
    *,
    label: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build comparable summary rows for M3-alone (`2512.18483v1-CausalClean`) and T01 Full."""
    rows: dict[str, dict[str, Any]] = {}
    ab_a = mvp_metrics.get("ablation_a_cert_test_modules", {})
    version_tag = label or ("T01 V2.0" if "m6_joint" in ab_a else "T01 V1.5.1")
    if "m3_behavior" in ab_a:
        m3 = ab_a["m3_behavior"]
        rows["m3_causal_clean"] = {
            "name": "m3_causal_clean",
            "display_name": "2512.18483v1-CausalClean (M3 DualGCN-GRU only)",
            "test": {**m3, "blocked_at_operating_point": None},
            "test_seen_users": None,
            "test_unseen_users_cold_start": None,
            "test_false_block_rates": None,
            "per_scenario": None,
            "pre_exfiltration_lead_time": None,
            "fit_seconds": mvp_metrics.get("fit_seconds"),
            "batch_amortized_ms_per_event": None,
        }
    test_m = mvp_metrics["test"]["malicious_event"]
    rcad_ml = mvp_metrics.get("rcad_ml_vs_full", {}).get("rcad_ml")
    if isinstance(rcad_ml, dict) and "test" in rcad_ml:
        rows["rcad_ml"] = {
            "name": "rcad_ml",
            "display_name": BASELINE_DISPLAY_NAMES["rcad_ml"],
            "test": rcad_ml["test"],
            "test_seen_users": rcad_ml.get("test_seen_users"),
            "test_unseen_users_cold_start": rcad_ml.get("test_unseen_users_cold_start"),
            "test_false_block_rates": rcad_ml.get("test_false_block_rates"),
            "per_scenario": rcad_ml.get("per_scenario"),
            "pre_exfiltration_lead_time": rcad_ml.get("pre_exfiltration_lead_time"),
            "fit_seconds": mvp_metrics.get("fit_seconds"),
            "batch_amortized_ms_per_event": mvp_metrics.get("latency", {}).get("batch_amortized_cert_ms_per_event"),
        }
    rows["t01_full"] = {
        "name": "t01_full",
        "display_name": f"**{version_tag} (Ours, Full System)**",
        "test": test_m,
        "test_seen_users": mvp_metrics["test_seen_users"]["malicious_event"],
        "test_unseen_users_cold_start": mvp_metrics["test_unseen_users_cold_start"]["malicious_event"],
        "test_false_block_rates": mvp_metrics["test_false_block_rates"],
        "per_scenario": mvp_metrics["per_scenario"],
        "pre_exfiltration_lead_time": mvp_metrics.get("pre_exfiltration_lead_time"),
        "fit_seconds": mvp_metrics.get("fit_seconds"),
        "batch_amortized_ms_per_event": mvp_metrics.get("latency", {}).get("batch_amortized_cert_ms_per_event"),
    }
    return rows


def _pct(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100.0 * float(v):.2f}%"


def _f4(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.4f}"


def render_baseline_comparison_md(
    results: dict[str, dict[str, Any]],
    *,
    meta: dict[str, Any] | None = None,
) -> str:
    """Render a PPT/paper-ready Markdown comparison table across all baselines and T01."""
    meta = meta or {}
    dataset_tag = str(
        meta.get("dataset_tag")
        or ("6.2" if "r62" in str(meta.get("config", "")).lower() else "5.2")
    )
    split_meta = meta.get("split")
    if isinstance(split_meta, dict) and all(k in split_meta for k in ("train", "val", "test")):
        tr, va, te = split_meta["train"], split_meta["val"], split_meta["test"]
        split_desc = f"Train {tr[0]}..{tr[1]} / Val {va[0]}..{va[1]} / Test {te[0]}..{te[1]}"
    else:
        split_desc = "Train Jan–Oct 2010 / Val Nov–Dec 2010 / Test Jan–May 2011"
    fpr_pct = f"{100.0 * float(meta.get('target_val_fpr', 0.01)):.1f}%"
    _fmt_i = lambda v: f"{int(v):,}" if isinstance(v, (int, np.integer)) else str(v)  # noqa: E731
    lines = [
        f"# T01 vs Top-Venue Baselines — Same-Protocol CERT r{dataset_tag} Benchmark (Table 1)",
        "",
        f"- **Protocol**: Strict temporal split ({split_desc}), "
        f"100% unsupervised (`purge=False`), zero cheat words, val-calibrated `{fpr_pct}` FPR threshold.",
        f"- **Scale**: {_fmt_i(meta.get('total_events', '?'))} total events | {_fmt_i(meta.get('test_events', '?'))} test events "
        f"({_fmt_i(meta.get('test_positives', '?'))} malicious) | {meta.get('unseen_users', '?')} cold-start unseen users | device: `{meta.get('device', '?')}`",
        "",
        "## 1. Main Event-Level Detection Comparison (Test Split)",
        "",
        "| Method | ROC-AUC | PR-AUC | R@0.1% | R@0.5% | R@1% | R@5% | @op Recall / FPR | ITAdmin Logon FB | Batch ms/ev |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    canonical = [
        k
        for k in (
            *ALL_BASELINES,
            *(f"{b}_plus_gates" for b in COUNTERFACTUAL_GATE_TARGETS),
            "m3_causal_clean",
            "rcad_ml",
            "t01_full",
        )
        if k in results
    ]
    order = canonical + [k for k in results if k not in canonical]
    for k in order:
        r = results[k]
        t = r["test"]
        op = t.get("blocked_at_operating_point")
        op_str = f"{_pct(op['recall'])} / {_pct(op['fpr'])}" if op else "—"
        fb = r.get("test_false_block_rates")
        it_fb = _pct(fb["benign_itadmin_cross_host_logon"]["false_block_rate"]) if fb else "—"
        lat = f"{r['batch_amortized_ms_per_event']:.4f}" if r.get("batch_amortized_ms_per_event") is not None else "—"
        lines.append(
            f"| {r['display_name']} | {_f4(t.get('roc_auc'))} | {_f4(t.get('pr_auc'))} | "
            f"{_pct(t.get('recall_at_fpr_0.001'))} | {_pct(t.get('recall_at_fpr_0.005'))} | "
            f"{_pct(t.get('recall_at_fpr_0.01'))} | {_pct(t.get('recall_at_fpr_0.05'))} | "
            f"{op_str} | {it_fb} | {lat} |"
        )

    # Every method is scored on the same test split, so they share the scenario set; the T01 row
    # carries it (r5.2: S1-S4; a scenario without control-plane events, r6.2 S5, is absent).
    reference = (results.get("t01_full") or next((r for r in results.values() if r.get("per_scenario")), {})).get("per_scenario") or {}
    scenario_ids = sorted(int(k.split("_")[1]) for k in reference) or [1, 2, 3, 4]
    lines += [
        "",
        "## 2. Seen vs Cold-Start Unseen Users & BTCE Pre-Exfiltration Capture",
        "",
        "| Method | Seen AUC / R@1% | Unseen (Cold-Start) AUC / R@1% / FPR | Pre-Exfil Insiders | Median Lead (h) | "
        f"{' / '.join(f'S{s}' for s in scenario_ids)} Event Recall |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k in order:
        r = results[k]
        if r.get("test_seen_users") is None:
            continue
        sn = r["test_seen_users"]
        un = r["test_unseen_users_cold_start"]
        un_op = un.get("blocked_at_operating_point") or {}
        lt = (r.get("pre_exfiltration_lead_time") or {}).get("overall", {})
        if lt:
            n_ins = int(lt.get("insiders_in_test", 0))
            if lt.get("pre_exfil_detected") is not None:
                n_pre = int(lt["pre_exfil_detected"])
            elif lt.get("pre_exfil_rate") is not None and n_ins > 0:
                n_pre = int(round(float(lt["pre_exfil_rate"]) * n_ins))
            else:
                n_pre = 0
            rate_val = lt.get("pre_exfil_rate")
            if rate_val is None and n_ins > 0:
                rate_val = n_pre / n_ins
            lt_str = f"{n_pre}/{n_ins} ({_pct(rate_val)})"
        else:
            lt_str = "—"
        lead_h = f"{lt['median_lead_time_before_end_hours']:.1f}" if lt and lt.get("median_lead_time_before_end_hours") is not None else "—"
        ps = r.get("per_scenario") or {}
        sc_str = " / ".join(_pct(ps.get(f"scenario_{i}", {}).get("event_recall")) for i in scenario_ids) if ps else "—"
        lines.append(
            f"| {r['display_name']} | {_f4(sn.get('roc_auc'))} / {_pct(sn.get('recall_at_fpr_0.01'))} | "
            f"{_f4(un.get('roc_auc'))} / {_pct(un.get('recall_at_fpr_0.01'))} / {_pct(un_op.get('fpr'))} | "
            f"{lt_str} | {lead_h} | {sc_str} |"
        )

    return "\n".join(lines) + "\n"
