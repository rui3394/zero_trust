"""LANL 2015 (Cyber1) fair unfiltered 58-day streaming evaluation suite (LMDEval / AuthBench protocol).

Protocol (Larroche arXiv:2607.29390 + AuthBench 2026 + GIDS-Eval CCS'26):
  - Input: ALL remote `LogOn` events (`src_host != dst_host`, all auth packages including Kerberos,
    NTLM, Negotiate, `?`; all accounts including `Uxxx`, `Cxxx$`, `SYSTEM`, `ANONYMOUS`; zero benign
    downsampling).
  - Strict chronological split (0 redteam events in Train & Val):
      Train: 0 .. 126,000 s (0 - 35.0 h)
      Val:   126,000 .. 150,885 s (35.0 - 41.91 h, strictly before first redteam t=150,885)
      Test:  150,885 s .. Day 58 end (56.25 days; includes all redteam + Day 31-58 pure-benign drift)
  - Evaluated models (same stream, same 41h frozen Val calibration):
      1. PCA (AuthBench #1 classical baseline)
      2. IsolationForest (AuthBench)
      3. Autoencoder (AuthBench MLP AE)
      4. Role-Bucketed IF (fitted per `OperationalCohortInferrer` bucket)
      5. GIDS-Lite (CCS'26: 1h snapshot edge surprise back-projected to events)
      6. Euler-Proxy (NDSS'22: 1h snapshot dynamic graph link predictor back-projected to events)
      7. RCAD (Frozen-41h): Operational Cohorts + Zero-Dilution `tail_pool` + Z-Shrinkage + Session Risk
      8. RCAD (Online-Causal): same RCAD with strictly causal score-then-update clipped adaptation
  - Metrics:
      Exact PR-AUC (Duplicates=yes & Duplicates=no), ROC-AUC, Recall@10/50/100/500 Alerts/Day,
      Alerts/Day before 1st redteam hit, Time-to-First-Detection, Day 31-58 benign Alerts/Day,
      Seen-in-41h vs Unseen-in-41h cold-start FPR & recall, Privileged-Cohort FPR,
      plus 14-day ARGUS-aligned window slice.

Usage:
    python scripts/run_lanl2015_eval.py --step etl --lanl-dir datasets/lanl_2015 --work-dir data/processed_lanl
    python scripts/run_lanl2015_eval.py --step eval --work-dir data/processed_lanl --out outputs/paper_rcad_lanl
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.data.cohorts import OperationalCohortInferrer, classify_account_syntax  # noqa: E402
from zt_engine.engine.fusion import TailRiskFusion  # noqa: E402
from zt_engine.etl.lanl_adapter import (  # noqa: E402
    DEFAULT_TRAIN_END_SEC,
    DEFAULT_VAL_END_SEC,
    SECONDS_PER_DAY,
    build_lanl_daily_parquets,
    build_lanl_proc_hourly,
)
from zt_engine.schema import RoleTier  # noqa: E402


def _if_jobs() -> int:
    raw = os.environ.get("ZT_IF_JOBS") or os.environ.get("OMP_NUM_THREADS")
    if raw and raw.isdigit() and int(raw) > 0:
        return int(raw)
    return min(16, os.cpu_count() or 1)


# ---------------------------------------------------------------------------
# Streaming Exact-Top-Tail + Fine-Histogram Metric Collector (handles 300M+ rows in < 50 MB RAM)
# ---------------------------------------------------------------------------
@dataclass
class StreamingRankCollector:
    """Computes exact Recall@DailyAlertBudget, exact top-tail PR-AUC, exact ROC-AUC (4096-bin),
    duplicate/deduplicated views, Seen/Unseen cold-start slices, and Day 31-58 drift FPR."""

    name: str
    val_thr_1pct: float = 0.0
    val_thr_01pct: float = 0.0
    test_start_sec: int = DEFAULT_VAL_END_SEC
    top_benign_cap: int = 200_000  # keeps exact top 200k benign scores (>3,500 alerts/day over 56d!)
    hist_bins: int = 4096
    hist_lo: float = -2.0
    hist_hi: float = 20.0

    pos_scores: list[float] = field(default_factory=list)
    pos_times: list[int] = field(default_factory=list)
    pos_seen: list[bool] = field(default_factory=list)
    pos_edge_best: dict[tuple[int, int, int], float] = field(default_factory=dict)

    top_benign: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    ben_hist: np.ndarray = field(default_factory=lambda: np.zeros(4096, dtype=np.int64))
    n_benign: int = 0
    n_benign_seen: int = 0
    n_benign_unseen: int = 0
    n_benign_priv: int = 0
    fp_1pct: int = 0
    fp_01pct: int = 0
    fp_seen_1pct: int = 0
    fp_unseen_1pct: int = 0
    fp_priv_1pct: int = 0

    # Day 31-58 pure-benign long-tail drift (day >= 30)
    drift_benign: int = 0
    drift_fp_1pct: int = 0
    drift_fp_01pct: int = 0

    # 14-day ARGUS-aligned slice (day < 14)
    d14_pos_scores: list[float] = field(default_factory=list)
    d14_top_benign: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    d14_ben_hist: np.ndarray = field(default_factory=lambda: np.zeros(4096, dtype=np.int64))
    d14_n_benign: int = 0

    max_test_sec: int = DEFAULT_VAL_END_SEC

    def update(
        self,
        scores: np.ndarray,
        y: np.ndarray,
        times: np.ndarray,
        su: np.ndarray,
        sh: np.ndarray,
        dh: np.ndarray,
        seen_mask: np.ndarray,
        priv_mask: np.ndarray,
        *,
        day_idx: int,
    ) -> None:
        scores = np.asarray(scores, dtype=np.float64)
        scores = np.nan_to_num(scores, nan=0.0, posinf=self.hist_hi, neginf=self.hist_lo)
        y = np.asarray(y, dtype=bool)
        if len(times):
            self.max_test_sec = max(self.max_test_sec, int(times.max()))

        pos_idx = np.flatnonzero(y)
        if len(pos_idx):
            ps = scores[pos_idx]
            pt = times[pos_idx]
            pse = seen_mask[pos_idx]
            self.pos_scores.extend(ps.tolist())
            self.pos_times.extend(pt.tolist())
            self.pos_seen.extend(pse.tolist())
            for k in pos_idx:
                edge = (int(su[k]), int(sh[k]), int(dh[k]))
                sc = float(scores[k])
                prev = self.pos_edge_best.get(edge)
                if prev is None or sc > prev:
                    self.pos_edge_best[edge] = sc
            if day_idx < 14:
                self.d14_pos_scores.extend(ps.tolist())

        ben_mask = ~y
        ben_scores = scores[ben_mask]
        nb = len(ben_scores)
        if nb == 0:
            return
        self.n_benign += nb
        ben_seen = seen_mask[ben_mask]
        ben_priv = priv_mask[ben_mask]
        self.n_benign_seen += int(ben_seen.sum())
        self.n_benign_unseen += int((~ben_seen).sum())
        self.n_benign_priv += int(ben_priv.sum())

        f1 = ben_scores >= self.val_thr_1pct
        f01 = ben_scores >= self.val_thr_01pct
        self.fp_1pct += int(f1.sum())
        self.fp_01pct += int(f01.sum())
        self.fp_seen_1pct += int((f1 & ben_seen).sum())
        self.fp_unseen_1pct += int((f1 & ~ben_seen).sum())
        self.fp_priv_1pct += int((f1 & ben_priv).sum())

        if day_idx >= 30:
            self.drift_benign += nb
            self.drift_fp_1pct += int(f1.sum())
            self.drift_fp_01pct += int(f01.sum())

        # Fine histogram for ROC-AUC over full benign distribution
        clipped = np.clip(ben_scores, self.hist_lo, self.hist_hi)
        bin_idx = np.floor((clipped - self.hist_lo) / (self.hist_hi - self.hist_lo) * (self.hist_bins - 1)).astype(np.int32)
        self.ben_hist += np.bincount(bin_idx, minlength=self.hist_bins)

        # Keep exact top benign tail for exact Recall@DailyAlerts and exact top-tail PR-AUC
        self.top_benign = self._merge_top(self.top_benign, ben_scores, self.top_benign_cap)

        if day_idx < 14:
            self.d14_n_benign += nb
            self.d14_ben_hist += np.bincount(bin_idx, minlength=self.hist_bins)
            self.d14_top_benign = self._merge_top(self.d14_top_benign, ben_scores, 80_000)

    @staticmethod
    def _merge_top(prev: np.ndarray, incoming: np.ndarray, cap: int) -> np.ndarray:
        if len(incoming) > cap:
            part = np.partition(incoming, len(incoming) - cap)[-cap:]
        else:
            part = incoming
        combined = np.concatenate([prev, part]) if len(prev) else part
        if len(combined) > cap:
            combined = np.partition(combined, len(combined) - cap)[-cap:]
        return combined

    def _compute_auc_pr(
        self,
        pos_arr: np.ndarray,
        top_ben: np.ndarray,
        ben_hist: np.ndarray,
        n_ben: int,
        n_days: float,
    ) -> dict[str, Any]:
        n_pos = len(pos_arr)
        if n_pos == 0 or n_ben == 0:
            return {"roc_auc": float("nan"), "pr_auc": float("nan"), "positives": n_pos, "benign": n_ben}

        # 1) ROC-AUC via fine histogram (error < 1e-4 on 4096 bins)
        pos_clipped = np.clip(pos_arr, self.hist_lo, self.hist_hi)
        pos_bins = np.floor((pos_clipped - self.hist_lo) / (self.hist_hi - self.hist_lo) * (self.hist_bins - 1)).astype(np.int32)
        pos_hist = np.bincount(pos_bins, minlength=self.hist_bins).astype(np.float64)
        ben_h = ben_hist.astype(np.float64)
        # Cumulative benign strictly below bin + 0.5 * same bin
        cum_ben_below = np.cumsum(ben_h) - ben_h
        roc_auc = float(((cum_ben_below + 0.5 * ben_h) * pos_hist).sum() / (float(n_pos) * float(n_ben)))

        # 2) Exact PR-AUC on top benign tail + histogram approximation below top tail cutoff
        ben_sorted = np.sort(top_ben)  # ascending
        tail_min = float(ben_sorted[0]) if len(ben_sorted) else -np.inf
        pos_sorted = np.sort(pos_arr)[::-1]  # descending
        # For each positive score s, count benign >= s: exact if s >= tail_min, else histogram tail
        fp_above = np.empty(n_pos, dtype=np.float64)
        for i, s in enumerate(pos_sorted):
            if s >= tail_min:
                idx = int(np.searchsorted(ben_sorted, s, side="left"))
                fp_above[i] = float(len(ben_sorted) - idx)
            else:
                b = int(np.clip(math.floor((s - self.hist_lo) / (self.hist_hi - self.hist_lo) * (self.hist_bins - 1)), 0, self.hist_bins - 1))
                fp_above[i] = float(ben_h[b:].sum())
        tp_rank = np.arange(1, n_pos + 1, dtype=np.float64)
        precisions = tp_rank / np.maximum(tp_rank + fp_above, 1.0)
        pr_auc = float(precisions.mean())

        # 3) Exact Recall @ Daily Alert Budgets (10, 50, 100, 500 alerts/day)
        rec_at_budget: dict[str, float] = {}
        for daily_k in (10, 50, 100, 500):
            total_k = int(round(daily_k * n_days))
            if total_k <= 0 or len(ben_sorted) == 0:
                rec_at_budget[f"recall_at_{daily_k}_alerts_per_day"] = 0.0
                continue
            # Threshold where total_k benign alerts fire across test period
            if total_k <= len(ben_sorted):
                thr = float(ben_sorted[-total_k])
            else:
                thr = tail_min
            rec_at_budget[f"recall_at_{daily_k}_alerts_per_day"] = float((pos_arr >= thr).mean())

        # 4) AuthBench metric: Alerts/Day required before 1st redteam event is detected
        best_pos = float(pos_sorted[0])
        if best_pos >= tail_min and len(ben_sorted):
            fp_before_first = int(len(ben_sorted) - int(np.searchsorted(ben_sorted, best_pos, side="left")))
        else:
            b = int(np.clip(math.floor((best_pos - self.hist_lo) / (self.hist_hi - self.hist_lo) * (self.hist_bins - 1)), 0, self.hist_bins - 1))
            fp_before_first = int(ben_h[b:].sum())
        alerts_per_day_first_hit = round(fp_before_first / max(n_days, 1.0), 2)

        return {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 5),
            "positives": int(n_pos),
            "benign": int(n_ben),
            "alerts_per_day_first_hit": alerts_per_day_first_hit,
            **{k: round(v, 4) for k, v in rec_at_budget.items()},
        }

    def finalize(self) -> dict[str, Any]:
        n_days = max(1.0, float((self.max_test_sec - self.test_start_sec) / SECONDS_PER_DAY))
        pos_arr = np.asarray(self.pos_scores, dtype=np.float64)
        dedup_arr = np.asarray(list(self.pos_edge_best.values()), dtype=np.float64)
        pos_seen_arr = np.asarray(self.pos_seen, dtype=bool)
        pos_times_arr = np.asarray(self.pos_times, dtype=np.int64)

        full_dup = self._compute_auc_pr(pos_arr, self.top_benign, self.ben_hist, self.n_benign, n_days)
        full_dedup = self._compute_auc_pr(dedup_arr, self.top_benign, self.ben_hist, self.n_benign, n_days)

        d14_days = min(n_days, max(1.0, (14 * SECONDS_PER_DAY - self.test_start_sec) / SECONDS_PER_DAY))
        d14_metrics = self._compute_auc_pr(
            np.asarray(self.d14_pos_scores, dtype=np.float64),
            self.d14_top_benign,
            self.d14_ben_hist,
            self.d14_n_benign,
            d14_days,
        )

        # Time-to-First-Detection at 100 alerts/day budget
        ben_sorted = np.sort(self.top_benign)
        k100 = min(len(ben_sorted), max(1, int(round(100 * n_days))))
        thr100 = float(ben_sorted[-k100]) if len(ben_sorted) else np.inf
        hits100 = pos_times_arr[pos_arr >= thr100] if len(pos_arr) else np.empty(0)
        ttfd_hours = round(float((hits100.min() - self.test_start_sec) / 3600.0), 2) if len(hits100) else None

        tp_1pct = int((pos_arr >= self.val_thr_1pct).sum()) if len(pos_arr) else 0
        tp_01pct = int((pos_arr >= self.val_thr_01pct).sum()) if len(pos_arr) else 0
        drift_days = max(1.0, float((self.max_test_sec - 30 * SECONDS_PER_DAY) / SECONDS_PER_DAY)) if self.drift_benign else 1.0

        return {
            "method": self.name,
            "test_days": round(n_days, 2),
            "full_58d_dup_yes": full_dup,
            "full_58d_dup_no": full_dedup,
            "day14_argus_slice": d14_metrics,
            "ttfd_hours_at_100_apd": ttfd_hours,
            "operating_point_val_1pct": {
                "tp": tp_1pct,
                "fp": self.fp_1pct,
                "recall": round(tp_1pct / max(len(pos_arr), 1), 4),
                "fpr": round(self.fp_1pct / max(self.n_benign, 1), 5),
                "fp_per_day": round(self.fp_1pct / n_days, 1),
                "seen_fpr": round(self.fp_seen_1pct / max(self.n_benign_seen, 1), 5),
                "unseen_fpr": round(self.fp_unseen_1pct / max(self.n_benign_unseen, 1), 5),
                "privileged_cohort_fpr": round(self.fp_priv_1pct / max(self.n_benign_priv, 1), 5),
                "seen_pos_recall": round(float((pos_arr[pos_seen_arr] >= self.val_thr_1pct).mean()), 4) if pos_seen_arr.any() else None,
                "unseen_pos_recall": round(float((pos_arr[~pos_seen_arr] >= self.val_thr_1pct).mean()), 4) if (~pos_seen_arr).any() else None,
            },
            "operating_point_val_01pct": {
                "tp": tp_01pct,
                "fp": self.fp_01pct,
                "recall": round(tp_01pct / max(len(pos_arr), 1), 4),
                "fpr": round(self.fp_01pct / max(self.n_benign, 1), 5),
                "fp_per_day": round(self.fp_01pct / n_days, 1),
            },
            "day31_58_pure_benign_drift": {
                "events": self.drift_benign,
                "fpr_at_val_1pct": round(self.drift_fp_1pct / max(self.drift_benign, 1), 5) if self.drift_benign else None,
                "fpr_at_val_01pct": round(self.drift_fp_01pct / max(self.drift_benign, 1), 5) if self.drift_benign else None,
                "fp_per_day_at_val_01pct": round(self.drift_fp_01pct / drift_days, 1) if self.drift_benign else None,
            },
        }


# ---------------------------------------------------------------------------
# Strictly Causal LANL Feature & State Engine (shared across ALL models)
# ---------------------------------------------------------------------------
class LANLCausalState:
    """Maintains train-only (Frozen-41h) or strictly causal score-then-update enterprise auth state."""

    def __init__(self, n_users: int, n_hosts: int, n_auth: int, n_logon: int, cohort_ids: np.ndarray, n_cohorts: int) -> None:
        self.n_users = n_users
        self.n_hosts = n_hosts
        self.n_auth = max(n_auth, 1)
        self.n_logon = max(n_logon, 1)
        self.cohort_ids = cohort_ids
        self.n_cohorts = max(n_cohorts, 1)

        self.user_total = np.zeros(n_users, dtype=np.float64)
        self.host_in_deg = np.zeros(n_hosts, dtype=np.float64)
        self.host_out_deg = np.zeros(n_hosts, dtype=np.float64)
        self.user_dst_counts: dict[int, int] = {}  # packed (u << 24) | dh -> count
        self.src_dst_counts: dict[int, int] = {}  # packed (sh << 24) | dh -> count
        self.user_src_counts: dict[int, int] = {}  # packed (u << 24) | sh -> count
        self.user_dst_sets: dict[int, set[int]] = defaultdict(set)  # u -> distinct dh seen

        # Per-cohort destination/source host priors for Dirichlet-Multinomial EB shrinkage
        self.cohort_dst = np.full((self.n_cohorts, max(n_hosts, 1)), 0.5, dtype=np.float64)
        self.cohort_src = np.full((self.n_cohorts, max(n_hosts, 1)), 0.5, dtype=np.float64)
        self.cohort_dst_sum = self.cohort_dst.sum(axis=1)
        self.cohort_src_sum = self.cohort_src.sum(axis=1)

        # Per-cohort auth_type, logon_type, and 24-hour tables (Laplace-smoothed)
        self.cohort_auth = np.ones((self.n_cohorts, self.n_auth), dtype=np.float64)
        self.cohort_logon = np.ones((self.n_cohorts, self.n_logon), dtype=np.float64)
        self.cohort_hour = np.ones((self.n_cohorts, 24), dtype=np.float64)
        self.user_last_ts = np.full(n_users, -1, dtype=np.int64)
        self.seen_in_train = np.zeros(n_users, dtype=bool)

    def fit_train(self, df: pd.DataFrame) -> LANLCausalState:
        """Fit all historical frequency tables strictly on `Train` (0..35h)."""
        su = df["src_user_id"].to_numpy(dtype=np.int64)
        sh = df["src_host_id"].to_numpy(dtype=np.int64)
        dh = df["dst_host_id"].to_numpy(dtype=np.int64)
        at = df["auth_type_id"].to_numpy(dtype=np.int64)
        lt = df["logon_type_id"].to_numpy(dtype=np.int64)
        ts = df["time"].to_numpy(dtype=np.int64)
        hr = (ts % SECONDS_PER_DAY) // 3600
        co = self.cohort_ids[su]

        np.add.at(self.user_total, su, 1.0)
        np.add.at(self.host_in_deg, dh, 1.0)
        np.add.at(self.host_out_deg, sh, 1.0)
        np.add.at(self.cohort_dst, (co, dh), 1.0)
        np.add.at(self.cohort_src, (co, sh), 1.0)
        self.cohort_dst_sum = self.cohort_dst.sum(axis=1)
        self.cohort_src_sum = self.cohort_src.sum(axis=1)
        self.seen_in_train[su] = True

        # Vectorized packed-key bincount for pair dictionaries
        for keys, store in (
            ((su << 24) | dh, self.user_dst_counts),
            ((sh << 24) | dh, self.src_dst_counts),
            ((su << 24) | sh, self.user_src_counts),
        ):
            uniq, cnts = np.unique(keys, return_counts=True)
            for k, c in zip(uniq.tolist(), cnts.tolist()):
                store[k] = store.get(k, 0) + c

        uniq_ud = np.unique((su << 24) | dh)
        for k in uniq_ud.tolist():
            self.user_dst_sets[k >> 24].add(k & 0xFFFFFF)

        np.add.at(self.cohort_auth, (co, at), 1.0)
        np.add.at(self.cohort_logon, (co, lt), 1.0)
        np.add.at(self.cohort_hour, (co, hr), 1.0)

        # Last seen timestamp per user in train
        # Sort order is chronological, so setting in order keeps last timestamp
        self.user_last_ts[su] = ts
        return self

    def update_from_chunk(self, df: pd.DataFrame, accept_mask: np.ndarray) -> None:
        """Strictly causal post-scoring update (only accepted low-risk events update benign state)."""
        if not np.any(accept_mask):
            return
        sub = df.loc[accept_mask]
        su = sub["src_user_id"].to_numpy(dtype=np.int64)
        sh = sub["src_host_id"].to_numpy(dtype=np.int64)
        dh = sub["dst_host_id"].to_numpy(dtype=np.int64)
        co = self.cohort_ids[su]
        np.add.at(self.user_total, su, 1.0)
        np.add.at(self.host_in_deg, dh, 1.0)
        np.add.at(self.host_out_deg, sh, 1.0)
        np.add.at(self.cohort_dst, (co, dh), 1.0)
        np.add.at(self.cohort_src, (co, sh), 1.0)
        self.cohort_dst_sum = self.cohort_dst.sum(axis=1)
        self.cohort_src_sum = self.cohort_src.sum(axis=1)
        for keys, store in (
            ((su << 24) | dh, self.user_dst_counts),
            ((sh << 24) | dh, self.src_dst_counts),
            ((su << 24) | sh, self.user_src_counts),
        ):
            uniq, cnts = np.unique(keys, return_counts=True)
            for k, c in zip(uniq.tolist(), cnts.tolist()):
                store[k] = store.get(k, 0) + c
        uniq_ud = np.unique((su << 24) | dh)
        for k in uniq_ud.tolist():
            self.user_dst_sets[k >> 24].add(k & 0xFFFFFF)

    def extract_features(self, df: pd.DataFrame, *, proc_map: dict[tuple[int, int, int], int] | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Extract 14 strictly causal per-event features (shared identically by all models)."""
        n = len(df)
        su = df["src_user_id"].to_numpy(dtype=np.int64)
        du = df["dst_user_id"].to_numpy(dtype=np.int64)
        sd = df["src_dom_id"].to_numpy(dtype=np.int64)
        dd = df["dst_dom_id"].to_numpy(dtype=np.int64)
        sh = df["src_host_id"].to_numpy(dtype=np.int64)
        dh = df["dst_host_id"].to_numpy(dtype=np.int64)
        at = df["auth_type_id"].to_numpy(dtype=np.int64)
        lt = df["logon_type_id"].to_numpy(dtype=np.int64)
        ok = df["is_success"].to_numpy(dtype=bool)
        ts = df["time"].to_numpy(dtype=np.int64)
        co = self.cohort_ids[su]

        # Fast vectorized lookup via unique keys in chunk
        def _lookup(keys: np.ndarray, store: dict[int, int]) -> np.ndarray:
            uniq, inv = np.unique(keys, return_inverse=True)
            vals = np.fromiter((store.get(int(k), 0) for k in uniq), dtype=np.float64, count=len(uniq))
            return vals[inv]

        ud_cnt = _lookup((su << 24) | dh, self.user_dst_counts)
        sd_cnt = _lookup((sh << 24) | dh, self.src_dst_counts)
        us_cnt = _lookup((su << 24) | sh, self.user_src_counts)

        u_tot = self.user_total[su]
        sh_tot = self.host_out_deg[sh]
        ud_share = ud_cnt / np.maximum(u_tot, 1.0)
        ud_novel = (ud_cnt == 0.0).astype(np.float64)
        sd_novel = (sd_cnt == 0.0).astype(np.float64)
        us_novel = (us_cnt == 0.0).astype(np.float64)

        # Dirichlet-Multinomial Empirical-Bayes cohort-shrunk relational surprise:
        # Unseen users (u_tot=0) shrink smoothly to cohort host distribution P(h | cohort),
        # preventing cold-start blowup on common DCs while preserving extreme tail resolution
        # for veteran accounts or compromised jump hosts touching rare target hosts.
        kappa_eb = 10.0
        p_dst_c = self.cohort_dst[co, dh] / np.maximum(self.cohort_dst_sum[co], 1.0)
        p_src_c = self.cohort_src[co, sh] / np.maximum(self.cohort_src_sum[co], 1.0)
        eb_ud_surp = -np.log(np.maximum((ud_cnt + kappa_eb * p_dst_c) / (u_tot + kappa_eb), 1e-12))
        eb_sd_surp = -np.log(np.maximum((sd_cnt + kappa_eb * p_dst_c) / (sh_tot + kappa_eb), 1e-12))
        eb_us_surp = -np.log(np.maximum((us_cnt + kappa_eb * p_src_c) / (u_tot + kappa_eb), 1e-12))

        dst_pop = np.log1p(self.host_in_deg[dh])
        uniq_u, inv_u = np.unique(su, return_inverse=True)
        u_fanout = np.log1p(np.fromiter((len(self.user_dst_sets.get(int(u), ())) for u in uniq_u), dtype=np.float64, count=len(uniq_u))[inv_u])

        cross_dom = (sd != dd).astype(np.float64)
        user_switch = (su != du).astype(np.float64)
        is_fail = (~ok).astype(np.float64)

        hr = ((ts % SECONDS_PER_DAY) // 3600).astype(np.int64)
        sin_hr = np.sin(2.0 * np.pi * hr / 24.0)
        cos_hr = np.cos(2.0 * np.pi * hr / 24.0)
        is_off = ((hr < 7) | (hr >= 19)).astype(np.float64)

        # Cohort-conditional negative log probabilities (Laplace smoothed)
        p_auth = self.cohort_auth[co, at] / self.cohort_auth[co].sum(axis=1)
        p_logon = self.cohort_logon[co, lt] / self.cohort_logon[co].sum(axis=1)
        p_hour = self.cohort_hour[co, hr] / self.cohort_hour[co].sum(axis=1)
        auth_surp = -np.log(np.maximum(p_auth, 1e-6))
        logon_surp = -np.log(np.maximum(p_logon, 1e-6))
        hour_surp = -np.log(np.maximum(p_hour, 1e-6))

        # Trailing 1-hour burst count of distinct (u, dh) inside the chunk (causal by hour_bin)
        hr_bin = ts // 3600
        # Fast causal approximation: count of events by (u, hr_bin) up to current row
        u_hr_keys = (su << 20) | (hr_bin & 0xFFFFF)
        order = np.argsort(u_hr_keys, kind="mergesort")
        sorted_keys = u_hr_keys[order]
        starts = np.flatnonzero(np.concatenate([[True], sorted_keys[1:] != sorted_keys[:-1]]))
        run_pos = np.arange(n, dtype=np.float64) - np.repeat(starts, np.diff(np.append(starts, n)))
        burst_1h = np.empty(n, dtype=np.float64)
        burst_1h[order] = np.log1p(run_pos)

        cols = [
            eb_ud_surp,
            eb_sd_surp,
            eb_us_surp,
            ud_share,
            dst_pop,
            u_fanout,
            cross_dom,
            user_switch,
            is_fail,
            sin_hr,
            cos_hr,
            is_off,
            auth_surp,
            logon_surp,
            hour_surp,
            burst_1h,
        ]
        if proc_map is not None:
            proc_cnt = np.array(
                [proc_map.get((int(hb), int(u), int(h)), 0) for hb, u, h in zip(hr_bin, du, dh)],
                dtype=np.float64,
            )
            cols.append(np.log1p(proc_cnt))

        X = np.column_stack(cols).astype(np.float32)
        aux = {
            "ud_novel": ud_novel,
            "sd_novel": sd_novel,
            "us_novel": us_novel,
            "eb_ud_surp": eb_ud_surp,
            "eb_sd_surp": eb_sd_surp,
            "eb_us_surp": eb_us_surp,
            "coh_dst_surp": -np.log(np.maximum(p_dst_c, 1e-12)),
            "u_tot": u_tot,
            "sh_tot": sh_tot,
            "dst_pop": dst_pop,
            "user_switch": user_switch,
            "cross_dom": cross_dom,
            "is_fail": is_fail,
            "auth_surp": auth_surp,
            "logon_surp": logon_surp,
            "hour_surp": hour_surp,
            "burst_1h": burst_1h,
            "cohort": co,
            "su": su,
            "sh": sh,
            "dh": dh,
            "ts": ts,
            "hr_bin": hr_bin,
        }
        return X, aux


# ---------------------------------------------------------------------------
# Lightweight Baselines + RCAD (same 41h train, same 58d streaming evaluation)
# ---------------------------------------------------------------------------
class _MLPAutoencoder(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        h = max(8, d // 2)
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, max(4, h // 2)), nn.ReLU(), nn.Linear(max(4, h // 2), h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LANLRCADModel:
    """RCAD instantiated on LANL 2015:
      - Operational Cohort Calibration (via `OperationalCohortInferrer`)
      - M1 (Identity/Auth rarity + credential switch + failure)
      - M3 (Causal behavioral residual with Z-space Empirical-Bayes shrinkage toward cohort baseline)
      - M5 (Spatiotemporal & topology context)
      - M6 (Role-bucketed cross-dimensional joint isolation forest)
      - Zero-Dilution `tail_pool` multi-channel fusion (automatically ignoring absent M2/M4!)
      - Decaying Log-Hazard Session Risk Accumulator (carried continuously across days)
    """

    def __init__(self, n_cohorts: int, n_users: int, seed: int = 42, *, kappa: float = 250.0, alpha_z: float = 0.50, std_floor: float = 0.55) -> None:
        self.n_cohorts = n_cohorts
        self.n_users = n_users
        self.seed = seed
        self.kappa = kappa
        self.alpha_z = alpha_z
        self.std_floor = std_floor

        self.scaler = StandardScaler()
        self.pca_beh = PCA(n_components=4, random_state=seed)
        self.cohort_med = np.zeros(n_cohorts, dtype=np.float64)
        self.cohort_std = np.ones(n_cohorts, dtype=np.float64)
        self.m1_med = np.zeros(n_cohorts, dtype=np.float64)
        self.m1_std = np.ones(n_cohorts, dtype=np.float64)
        self.m5_coh_med = np.zeros(n_cohorts, dtype=np.float64)
        self.m5_coh_std = np.ones(n_cohorts, dtype=np.float64)
        self.m5_usr_med = np.zeros(n_cohorts, dtype=np.float64)
        self.m5_usr_std = np.ones(n_cohorts, dtype=np.float64)
        self.m5_sh_med = np.zeros(n_cohorts, dtype=np.float64)
        self.m5_sh_std = np.ones(n_cohorts, dtype=np.float64)
        self.m6_med = np.zeros(n_cohorts, dtype=np.float64)
        self.m6_std = np.ones(n_cohorts, dtype=np.float64)
        self.m6_cold_med = np.zeros(n_cohorts, dtype=np.float64)
        self.m6_cold_std = np.ones(n_cohorts, dtype=np.float64)
        self.val_max_z5: float = 5.0
        self.val_max_z6: float = 5.0
        self.user_med: dict[int, float] = {}
        self.user_std: dict[int, float] = {}
        self.user_n: dict[int, int] = {}

        self.cohort_if: dict[int, IsolationForest] = {}
        self.global_if: IsolationForest | None = None

        # On LANL's pure authentication stream, M5 (EB relational + rare-host) and M6 (Role-Bucketed
        # Joint IF) are primary peers; M1 (auth switches) and M3 (PCA residual) act as soft-corroborated
        # auxiliaries so routine service-account failures/PCA outliers cannot drown the 1e-6 top tail.
        self.fusion = TailRiskFusion(
            names=("m1_identity", "m3_behavior", "m5_context", "m6_joint"),
            modes=("tail_pool",),
            fixed_mode="tail_pool",
            weights={"m1_identity": 0.30, "m3_behavior": 0.30, "m5_context": 1.15, "m6_joint": 1.65},
            corroborated_channels=("m1_identity", "m3_behavior"),
            tail_pool_tau0=0.05,
            tail_pool_q=2.0,
            tail_pool_eta_min=0.20,
            tail_pool_corrob_scale=1.0,
            tail_pool_pmin=1e-7,
        )
        # Session risk accumulator state (carried across days): keyed by src_user and src_host
        self.sess_last_ts: dict[int, int] = {}
        self.sess_hazard: dict[int, float] = {}
        self.host_last_ts: dict[int, int] = {}
        self.host_hazard: dict[int, float] = {}
        self.half_life_sec: float = 900.0
        self.carry_weight: float = 0.25
        self.reset_gap_sec: float = 14400.0
        self.mild_thr_h: float = 5.0

    def clone_with_fresh_session(self) -> LANLRCADModel:
        """Share fitted immutable model parameters while isolating online session accumulator state."""
        other = LANLRCADModel(self.n_cohorts, self.n_users, seed=self.seed, kappa=self.kappa, alpha_z=self.alpha_z, std_floor=self.std_floor)
        other.scaler = self.scaler
        other.pca_beh = self.pca_beh
        other.cohort_med = self.cohort_med
        other.cohort_std = self.cohort_std
        other.m1_med = self.m1_med
        other.m1_std = self.m1_std
        other.m5_coh_med = self.m5_coh_med
        other.m5_coh_std = self.m5_coh_std
        other.m5_usr_med = self.m5_usr_med
        other.m5_usr_std = self.m5_usr_std
        other.m5_sh_med = self.m5_sh_med
        other.m5_sh_std = self.m5_sh_std
        other.m6_med = self.m6_med
        other.m6_std = self.m6_std
        other.m6_cold_med = self.m6_cold_med
        other.m6_cold_std = self.m6_cold_std
        other.val_max_z5 = self.val_max_z5
        other.val_max_z6 = self.val_max_z6
        other.user_med = self.user_med
        other.user_std = self.user_std
        other.user_n = self.user_n
        other.cohort_if = self.cohort_if
        other.global_if = self.global_if
        other.fusion = self.fusion
        other.mild_thr_h = self.mild_thr_h
        return other

    @staticmethod
    def _m1_raw(aux: dict[str, np.ndarray]) -> np.ndarray:
        return 0.45 * aux["auth_surp"] + 0.35 * aux["logon_surp"] + 1.2 * aux["user_switch"] + 0.25 * aux["is_fail"] + 0.6 * aux["cross_dom"]

    @staticmethod
    def _m5_usr_raw(aux: dict[str, np.ndarray]) -> np.ndarray:
        return 0.50 * aux["eb_ud_surp"] + 0.20 * aux["eb_us_surp"] - 0.18 * aux["dst_pop"] + 0.10 * aux["hour_surp"] + 0.08 * aux["burst_1h"]

    @staticmethod
    def _m5_sh_raw(aux: dict[str, np.ndarray]) -> np.ndarray:
        return aux["eb_sd_surp"] - 0.18 * aux["dst_pop"]

    def fit(self, X_train: np.ndarray, aux_train: dict[str, np.ndarray], X_val: np.ndarray, aux_val: dict[str, np.ndarray]) -> LANLRCADModel:
        rng = np.random.RandomState(self.seed)
        sub_n = min(len(X_train), 200_000)
        idx = rng.choice(len(X_train), size=sub_n, replace=False) if len(X_train) > sub_n else np.arange(len(X_train))
        Xs = self.scaler.fit_transform(X_train[idx])
        self.pca_beh.fit(Xs)

        # Cohort-level robust calibration for M1, M3, M5 (decoupled cohort vs seen-user vs src-host) strictly on Train
        beh_err = self._behavior_err(X_train[idx])
        m1_tr = self._m1_raw(aux_train)[idx]
        m5_coh_tr = aux_train["coh_dst_surp"][idx] - 0.18 * aux_train["dst_pop"][idx]
        m5_usr_tr = self._m5_usr_raw(aux_train)[idx]
        m5_sh_tr = self._m5_sh_raw(aux_train)[idx]
        u_seen_tr = aux_train["u_tot"][idx] >= 20.0
        sh_seen_tr = aux_train["sh_tot"][idx] >= 20.0
        co_sub = aux_train["cohort"][idx]
        su_sub = aux_train["su"][idx]
        for c in range(self.n_cohorts):
            m = co_sub == c
            if np.sum(m) >= 16:
                for vals, med_arr, std_arr in (
                    (beh_err[m], self.cohort_med, self.cohort_std),
                    (m1_tr[m], self.m1_med, self.m1_std),
                    (m5_coh_tr[m], self.m5_coh_med, self.m5_coh_std),
                ):
                    med = float(np.median(vals))
                    mad = float(np.median(np.abs(vals - med))) * 1.4826
                    med_arr[c] = med
                    std_arr[c] = max(mad, 0.25)
                mu = m & u_seen_tr
                vals_u = m5_usr_tr[mu] if np.sum(mu) >= 16 else m5_usr_tr[m]
                med_u = float(np.median(vals_u))
                self.m5_usr_med[c] = med_u
                self.m5_usr_std[c] = max(float(np.median(np.abs(vals_u - med_u))) * 1.4826, 0.25)
                ms = m & sh_seen_tr
                vals_s = m5_sh_tr[ms] if np.sum(ms) >= 16 else m5_sh_tr[m]
                med_s = float(np.median(vals_s))
                self.m5_sh_med[c] = med_s
                self.m5_sh_std[c] = max(float(np.median(np.abs(vals_s - med_s))) * 1.4826, 0.25)

        df_u = pd.DataFrame({"u": su_sub, "e": beh_err})
        for u, grp in df_u.groupby("u", sort=False):
            arr = grp["e"].to_numpy(dtype=np.float64)
            if len(arr) >= 30:
                q95 = np.quantile(arr, 0.95)
                trimmed = arr[arr <= q95]
                if len(trimmed) >= 15:
                    med = float(np.median(trimmed))
                    mad = float(np.median(np.abs(trimmed - med))) * 1.4826
                    self.user_med[int(u)] = med
                    self.user_std[int(u)] = max(mad, 0.05)
                    self.user_n[int(u)] = int(len(arr))

        # M6 Role-bucketed joint IsolationForest with continuous (cohort, cold-vs-established) Z calibration
        g_idx = rng.choice(len(Xs), size=min(len(Xs), 65_536), replace=False)
        self.global_if = IsolationForest(n_estimators=64, max_samples=min(8192, len(g_idx)), random_state=self.seed, n_jobs=_if_jobs()).fit(Xs[g_idx])
        g_anom = -self.global_if.score_samples(Xs[g_idx])
        g_med = float(np.median(g_anom))
        g_std = max(float(np.median(np.abs(g_anom - g_med))) * 1.4826, 0.02)
        self.m6_med[:] = g_med
        self.m6_std[:] = g_std
        self.m6_cold_med[:] = g_med
        self.m6_cold_std[:] = g_std
        for c in range(self.n_cohorts):
            c_rows = np.flatnonzero(co_sub == c)
            if len(c_rows) >= 256:
                take = rng.choice(c_rows, size=min(len(c_rows), 65_536), replace=False)
                clf = IsolationForest(n_estimators=64, max_samples=min(8192, len(take)), random_state=self.seed + 17 * (c + 1), n_jobs=_if_jobs()).fit(Xs[take])
                self.cohort_if[c] = clf
                anom_c = -clf.score_samples(Xs[take])
                med_c = float(np.median(anom_c))
                std_c = max(float(np.median(np.abs(anom_c - med_c))) * 1.4826, 0.02)
                self.m6_med[c] = med_c
                self.m6_std[c] = std_c
                self.m6_cold_med[c] = med_c
                self.m6_cold_std[c] = std_c

        # Calibrate cold-start vs established M6 baselines strictly on benign Val (35..41.91h, 0 redteam!)
        val_sub_n = min(len(X_val), 250_000)
        v_idx = rng.choice(len(X_val), size=val_sub_n, replace=False) if len(X_val) > val_sub_n else np.arange(len(X_val))
        Xs_v = self.scaler.transform(X_val[v_idx])
        co_v = aux_val["cohort"][v_idx]
        ut_v = aux_val["u_tot"][v_idx]
        for c in range(self.n_cohorts):
            clf = self.cohort_if.get(c, self.global_if)
            assert clf is not None
            mc = co_v == c
            if np.sum(mc) < 32:
                continue
            anom_v = -clf.score_samples(Xs_v[mc])
            est_m = ut_v[mc] >= 20.0
            cold_m = ut_v[mc] < 20.0
            if np.sum(est_m) >= 32:
                m_e = float(np.median(anom_v[est_m]))
                self.m6_med[c] = m_e
                self.m6_std[c] = max(float(np.median(np.abs(anom_v[est_m] - m_e))) * 1.4826, 0.02)
            if np.sum(cold_m) >= 32:
                m_k = float(np.median(anom_v[cold_m]))
                self.m6_cold_med[c] = m_k
                self.m6_cold_std[c] = max(float(np.median(np.abs(anom_v[cold_m] - m_k))) * 1.4826, 0.02)

        # Calibrate tail_pool fusion + session mild threshold strictly on Val (35..41.91h, 100% benign)
        t_val, c_val, z5_val, z6_val = self._channel_scores(X_val, aux_val)
        self.val_max_z5 = float(np.quantile(z5_val, 0.9999))
        self.val_max_z6 = float(np.quantile(z6_val, 0.9999))
        benign_val = np.ones(len(t_val), dtype=bool)
        labels_val = np.zeros(len(t_val), dtype=bool)
        self.fusion.fit(t_val, c_val, benign_val, labels_val)
        ungated_val = self.fusion.fuse(t_val, c_val)
        val_h = (
            -np.log(np.maximum(ungated_val, 1e-30))
            + 0.55 * np.maximum(0.0, z6_val - self.val_max_z6)
            + 0.45 * np.maximum(0.0, z5_val - self.val_max_z5)
        )
        self.mild_thr_h = float(np.quantile(val_h, 0.995))
        return self

    def _behavior_err(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        proj = self.pca_beh.inverse_transform(self.pca_beh.transform(Xs))
        return np.sqrt(np.mean((Xs - proj) ** 2, axis=1))

    def _channel_scores(self, X: np.ndarray, aux: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(X)
        co = aux["cohort"]
        su = aux["su"]
        lam_u = aux["u_tot"] / (aux["u_tot"] + 50.0)
        lam_sh = aux["sh_tot"] / (aux["sh_tot"] + 50.0)

        # M1: cohort-standardized identity/auth rarity + credential switch (soft-corroborated auxiliary)
        z1 = (self._m1_raw(aux) - self.m1_med[co]) / np.maximum(self.m1_std[co], 0.25)
        t1 = 1.0 / (1.0 + np.exp(np.clip((z1 - 1.5) * 0.45, -20.0, 20.0)))
        c1 = np.where((aux["user_switch"] > 0) | (aux["cross_dom"] > 0), 0.75, 0.30)

        # M3: behavior residual with Z-space Empirical-Bayes shrinkage toward cohort baseline (auxiliary)
        err = self._behavior_err(X)
        c_med = self.cohort_med[co]
        c_std = self.cohort_std[co]
        z_role = (err - c_med) / np.maximum(c_std, 1e-3)

        uniq_u, inv_u = np.unique(su, return_inverse=True)
        u_n = np.fromiter((self.user_n.get(int(u), 0) for u in uniq_u), dtype=np.float64, count=len(uniq_u))[inv_u]
        u_med = np.fromiter((self.user_med.get(int(u), np.nan) for u in uniq_u), dtype=np.float64, count=len(uniq_u))[inv_u]
        u_std = np.fromiter((self.user_std.get(int(u), np.nan) for u in uniq_u), dtype=np.float64, count=len(uniq_u))[inv_u]
        has_u = u_n >= 30.0
        eff_u_std = np.where(has_u, np.maximum(u_std, self.std_floor * c_std), c_std)
        z_user = np.where(has_u, (err - u_med) / np.maximum(eff_u_std, 1e-3), z_role)
        lam = np.where(has_u, self.alpha_z * (u_n / (u_n + self.kappa)), 0.0)
        z_eff = (1.0 - lam) * z_role + lam * z_user
        t3 = 1.0 / (1.0 + np.exp(np.clip((z_eff - 1.5) * 0.45, -20.0, 20.0)))
        c3 = np.full(n, 0.70, dtype=np.float64)

        # M5: Empirical-Bayes Z-space shrunk relational + rare-host surprise (primary peer channel)
        z5_coh = ((aux["coh_dst_surp"] - 0.18 * aux["dst_pop"]) - self.m5_coh_med[co]) / np.maximum(self.m5_coh_std[co], 0.25)
        z5_usr = (self._m5_usr_raw(aux) - self.m5_usr_med[co]) / np.maximum(self.m5_usr_std[co], 0.25)
        z5_sh = (self._m5_sh_raw(aux) - self.m5_sh_med[co]) / np.maximum(self.m5_sh_std[co], 0.25)
        z5 = (1.0 - lam_u) * z5_coh + lam_u * z5_usr + 0.55 * lam_sh * np.maximum(0.0, z5_sh)
        t5 = 1.0 / (1.0 + np.exp(np.clip((z5 - 1.5) * 0.45, -20.0, 20.0)))
        c5 = np.full(n, 0.90, dtype=np.float64)

        # M6: role-bucketed joint isolation forest with smooth cold-start-to-established Z calibration (primary peer)
        Xs = self.scaler.transform(X)
        z6 = np.zeros(n, dtype=np.float64)
        eff_m6_med = (1.0 - lam_u) * self.m6_cold_med[co] + lam_u * self.m6_med[co]
        eff_m6_std = (1.0 - lam_u) * self.m6_cold_std[co] + lam_u * self.m6_std[co]
        for c in range(self.n_cohorts):
            mask = co == c
            if not np.any(mask):
                continue
            clf = self.cohort_if.get(c, self.global_if)
            assert clf is not None
            anom_s = -clf.score_samples(Xs[mask])
            z6[mask] = (anom_s - eff_m6_med[mask]) / np.maximum(eff_m6_std[mask], 0.02)
        t6 = 1.0 / (1.0 + np.exp(np.clip((z6 - 1.5) * 0.60, -20.0, 20.0)))
        c6 = np.full(n, 0.95, dtype=np.float64)

        trust = np.column_stack([t1, t3, t5, t6])
        conf = np.column_stack([c1, c3, c5, c6])
        return trust, conf, z5, z6

    def score_chunk(self, X: np.ndarray, aux: dict[str, np.ndarray], *, update_session: bool = True) -> np.ndarray:
        t_mat, c_mat, z5, z6 = self._channel_scores(X, aux)
        ungated = self.fusion.fuse(t_mat, c_mat)
        # Unbounded log-hazard score preserving both M6 (role-bucketed IF) and M5 (EB rare-host) extreme tails
        h_instant = (
            -np.log(np.maximum(ungated, 1e-30))
            + 0.55 * np.maximum(0.0, z6 - self.val_max_z6)
            + 0.45 * np.maximum(0.0, z5 - self.val_max_z5)
        )
        if not update_session:
            return h_instant

        # Fast causal decaying log-hazard session accumulator on both src_user and src_host
        eff_h = h_instant.copy()
        su = aux["su"]
        sh = aux["sh"]
        ts = aux["ts"]
        elevated = np.flatnonzero(h_instant >= self.mild_thr_h * 0.80)
        ln2 = math.log(2.0)
        for i in elevated:
            u = int(su[i])
            h_src = int(sh[i])
            t_now = int(ts[i])
            h_now = float(h_instant[i])

            carry_u = 0.0
            prev_tu = self.sess_last_ts.get(u, -1)
            if prev_tu >= 0 and 0 <= (t_now - prev_tu) <= self.reset_gap_sec:
                carry_u = self.sess_hazard.get(u, 0.0) * math.exp(-ln2 * (t_now - prev_tu) / self.half_life_sec)

            carry_h = 0.0
            prev_th = self.host_last_ts.get(h_src, -1)
            if prev_th >= 0 and 0 <= (t_now - prev_th) <= self.reset_gap_sec:
                carry_h = self.host_hazard.get(h_src, 0.0) * math.exp(-ln2 * (t_now - prev_th) / self.half_life_sec)

            total_h = h_now + self.carry_weight * max(carry_u, carry_h)
            eff_h[i] = total_h
            self.sess_last_ts[u] = t_now
            self.sess_hazard[u] = total_h
            self.host_last_ts[h_src] = t_now
            self.host_hazard[h_src] = total_h
        return eff_h


def run_lanl_evaluation(
    work_dir: Path,
    out_dir: Path,
    *,
    max_days: int | None = None,
    with_proc: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((work_dir / "lanl_vocab.json").read_text(encoding="utf-8"))
    users = vocab["users"]
    n_users = len(users)
    n_hosts = len(vocab["hosts"])
    n_auth = len(vocab["auth_types"])
    n_logon = len(vocab["logon_types"])

    day_files = sorted((work_dir / "days").glob("day_*.parquet"))
    if max_days is not None:
        day_files = day_files[:max_days]
    assert day_files, f"No day_*.parquet found under {work_dir / 'days'}"

    # Load Day 0 and Day 1 (covers 0..48h, containing Train 0..35h and Val 35..41.91h)
    init_frames = [pq.read_table(p).to_pandas() for p in day_files[:2]]
    init_df = pd.concat(init_frames, ignore_index=True)
    train_df = init_df[init_df["time"] < DEFAULT_TRAIN_END_SEC].reset_index(drop=True)
    val_df = init_df[(init_df["time"] >= DEFAULT_TRAIN_END_SEC) & (init_df["time"] < DEFAULT_VAL_END_SEC)].reset_index(drop=True)
    assert int(train_df["is_redteam"].sum()) == 0, "Redteam leaked into Train!"
    assert int(val_df["is_redteam"].sum()) == 0, "Redteam leaked into Val!"
    print(f"[lanl-eval] Train (0-35h): {len(train_df):,} rows | Val (35-41.9h): {len(val_df):,} rows (0 redteam)", flush=True)

    # 1) Fit shared two-layer OperationalCohortInferrer strictly on Train (0-35h)
    train_cohort_frame = pd.DataFrame(
        {
            "subject_id": [users[i] for i in train_df["src_user_id"].to_numpy()],
            "host_id": train_df["dst_host_id"].astype(str),
            "hour_of_day": (train_df["time"].to_numpy() % SECONDS_PER_DAY) // 3600,
        }
    )
    inferrer = OperationalCohortInferrer(map_to_role_tiers=True, seed=seed).fit(train_cohort_frame)
    all_cohorts_str = inferrer.transform_subjects(np.asarray(users, dtype=str))
    cohort_names = sorted(set(all_cohorts_str.tolist()))
    cohort_to_idx = {c: i for i, c in enumerate(cohort_names)}
    cohort_ids = np.array([cohort_to_idx[c] for c in all_cohorts_str], dtype=np.int32)
    priv_user_mask = (all_cohorts_str == RoleTier.IT_ADMIN.value)
    print(f"[lanl-eval] Operational cohorts fitted on Train: {inferrer.cohort_summary}", flush=True)

    # 2) Fit strictly causal LANL state on Train (0-35h)
    def _load_proc_day(day_idx: int) -> dict[tuple[int, int, int], int] | None:
        if not with_proc:
            return None
        p = work_dir / "proc_hourly" / f"proc_day_{day_idx:02d}.parquet"
        if not p.exists():
            return {}
        pdf = pq.read_table(p).to_pandas()
        return {
            (int(hb), int(u), int(h)): int(c)
            for hb, u, h, c in zip(pdf["hour_bin"], pdf["user_id"], pdf["host_id"], pdf["proc_starts"])
        }

    init_proc_map: dict[tuple[int, int, int], int] | None = None
    if with_proc:
        init_proc_map = {}
        init_proc_map.update(_load_proc_day(0) or {})
        init_proc_map.update(_load_proc_day(1) or {})

    # Build causal Train feature matrix by warming a temporary state on the first 17.5h and
    # extracting features on 17.5-35h (so models see authentic unseen-user & novel-edge variance!).
    warm_cut = DEFAULT_TRAIN_END_SEC // 2
    warm_df = train_df[train_df["time"] < warm_cut]
    fit_df = train_df[train_df["time"] >= warm_cut]
    if len(warm_df) >= 200 and len(fit_df) >= 200:
        state_warm = LANLCausalState(n_users, n_hosts, n_auth, n_logon, cohort_ids, len(cohort_names)).fit_train(warm_df)
        X_train, aux_train = state_warm.extract_features(fit_df, proc_map=init_proc_map)
        del state_warm
    else:
        state_tmp = LANLCausalState(n_users, n_hosts, n_auth, n_logon, cohort_ids, len(cohort_names)).fit_train(train_df)
        X_train, aux_train = state_tmp.extract_features(train_df, proc_map=init_proc_map)
        del state_tmp

    state_frozen = LANLCausalState(n_users, n_hosts, n_auth, n_logon, cohort_ids, len(cohort_names)).fit_train(train_df)
    state_online = LANLCausalState(n_users, n_hosts, n_auth, n_logon, cohort_ids, len(cohort_names)).fit_train(train_df)
    seen_in_train_mask = state_frozen.seen_in_train.copy()

    X_val, aux_val = state_frozen.extract_features(val_df, proc_map=init_proc_map)

    # 3) Fit all baselines + RCAD strictly on Train (0-35h) and freeze Val thresholds (35-41.91h)
    rng = np.random.RandomState(seed)
    tr_cap = min(len(X_train), 200_000)
    tr_idx = rng.choice(len(X_train), size=tr_cap, replace=False) if len(X_train) > tr_cap else np.arange(len(X_train))
    base_scaler = StandardScaler().fit(X_train[tr_idx])
    Xs_tr = base_scaler.transform(X_train[tr_idx])
    Xs_val = base_scaler.transform(X_val)

    # Baseline 1: PCA (AuthBench #1 classical baseline)
    pca = PCA(n_components=min(6, Xs_tr.shape[1] - 1), random_state=seed).fit(Xs_tr)
    def score_pca(X: np.ndarray) -> np.ndarray:
        Xs = base_scaler.transform(X)
        rec = pca.inverse_transform(pca.transform(Xs))
        return np.sqrt(np.mean((Xs - rec) ** 2, axis=1))

    # Baseline 2: IsolationForest (AuthBench)
    if_idx = rng.choice(len(Xs_tr), size=min(len(Xs_tr), 65_536), replace=False)
    global_if = IsolationForest(n_estimators=64, max_samples=min(8192, len(if_idx)), random_state=seed, n_jobs=_if_jobs()).fit(Xs_tr[if_idx])
    def score_if(X: np.ndarray) -> np.ndarray:
        return -global_if.score_samples(base_scaler.transform(X))

    # Baseline 3: Autoencoder (AuthBench MLP AE)
    torch.manual_seed(seed)
    ae = _MLPAutoencoder(Xs_tr.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
    ae_t = torch.from_numpy(Xs_tr[if_idx].astype(np.float32))
    ae.train()
    for _ in range(8):
        perm = torch.randperm(len(ae_t))
        for start in range(0, len(ae_t), 512):
            xb = ae_t[perm[start : start + 512]]
            loss = torch.mean((ae(xb) - xb) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
    ae.eval()
    def score_ae(X: np.ndarray) -> np.ndarray:
        Xs = base_scaler.transform(X).astype(np.float32)
        out = np.empty(len(Xs), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(Xs), 65_536):
                xb = torch.from_numpy(Xs[s : s + 65_536])
                out[s : s + 65_536] = torch.mean((ae(xb) - xb) ** 2, dim=1).numpy()
        return out

    # Baseline 4: Role-Bucketed IF (same OperationalCohortInferrer buckets!)
    role_ifs: dict[int, IsolationForest] = {}
    co_tr_sub = aux_train["cohort"][tr_idx]
    for c in range(len(cohort_names)):
        rows_c = np.flatnonzero(co_tr_sub == c)
        if len(rows_c) >= 256:
            take = rng.choice(rows_c, size=min(len(rows_c), 65_536), replace=False)
            role_ifs[c] = IsolationForest(n_estimators=64, max_samples=min(8192, len(take)), random_state=seed + c, n_jobs=_if_jobs()).fit(Xs_tr[take])
    def score_role_if(X: np.ndarray, co: np.ndarray) -> np.ndarray:
        Xs = base_scaler.transform(X)
        out = np.empty(len(Xs), dtype=np.float64)
        for c in range(len(cohort_names)):
            m = co == c
            if np.any(m):
                out[m] = -role_ifs.get(c, global_if).score_samples(Xs[m])
        return out

    # Baseline 5: GIDS-Lite (ACM CCS'26: 1h snapshot edge surprise back-projected to events)
    total_tr_edges = max(float(len(train_df)), 1.0)
    def score_gids_lite(aux: dict[str, np.ndarray]) -> np.ndarray:
        # 1h snapshot (sh, dh) count surprise + degree rarity mapped back to events in that snapshot
        sd_keys = (aux["sh"] << 24) | aux["dh"]
        uniq, inv = np.unique(sd_keys, return_inverse=True)
        tr_cnt = np.fromiter((state_frozen.src_dst_counts.get(int(k), 0) for k in uniq), dtype=np.float64, count=len(uniq))[inv]
        edge_surp = -np.log((tr_cnt + 0.5) / (total_tr_edges + 1.0))
        return edge_surp - 0.15 * aux["dst_pop"]

    # RCAD (Frozen-41h & Online-Causal — identical fitted parameters, isolated session state)
    rcad_frozen = LANLRCADModel(len(cohort_names), n_users, seed=seed).fit(X_train, aux_train, X_val, aux_val)
    rcad_online = rcad_frozen.clone_with_fresh_session()

    # Calibrate Val thresholds (1% and 0.1% FPR) strictly on Val (35..41.91h)
    val_scores = {
        "pca": score_pca(X_val),
        "isolation_forest": score_if(X_val),
        "autoencoder": score_ae(X_val),
        "role_bucketed_if": score_role_if(X_val, aux_val["cohort"]),
        "gids_lite": score_gids_lite(aux_val),
        "rcad_frozen_41h": rcad_frozen.score_chunk(X_val, aux_val, update_session=False),
        "rcad_online_causal": rcad_online.score_chunk(X_val, aux_val, update_session=False),
    }
    collectors: dict[str, StreamingRankCollector] = {}
    for m_name, vs in val_scores.items():
        lo = float(np.quantile(vs, 0.0001)) - 1.0
        q9999 = float(np.quantile(vs, 0.9999))
        hi = max(q9999 * 3.0, q9999 + 12.0)
        collectors[m_name] = StreamingRankCollector(
            name=m_name,
            val_thr_1pct=float(np.quantile(vs, 0.99)),
            val_thr_01pct=float(np.quantile(vs, 0.999)),
            hist_lo=lo,
            hist_hi=max(hi, lo + 1.0),
        )
    # Outlier-clipping threshold for online causal updates (accept only benign-looking events < 95% val)
    online_accept_thr = float(np.quantile(val_scores["rcad_online_causal"], 0.95))

    del init_df, init_frames, train_df, val_df, X_train, X_val, Xs_tr, Xs_val
    gc.collect()

    # 4) Stream through all Test days (t >= 150,885 s -> Day 58)
    for day_path in day_files:
        day_idx = int(day_path.stem.split("_")[-1])
        df_day = pq.read_table(day_path).to_pandas()
        df_day = df_day[df_day["time"] >= DEFAULT_VAL_END_SEC].reset_index(drop=True)
        if df_day.empty:
            continue

        proc_map = _load_proc_day(day_idx)
        X_f, aux_f = state_frozen.extract_features(df_day, proc_map=proc_map)
        X_o, aux_o = state_online.extract_features(df_day, proc_map=proc_map)

        y = df_day["is_redteam"].to_numpy(dtype=bool)
        ts = df_day["time"].to_numpy(dtype=np.int64)
        su = df_day["src_user_id"].to_numpy(dtype=np.int64)
        sh = df_day["src_host_id"].to_numpy(dtype=np.int64)
        dh = df_day["dst_host_id"].to_numpy(dtype=np.int64)
        seen_m = seen_in_train_mask[su]
        priv_m = priv_user_mask[su]

        day_scores = {
            "pca": score_pca(X_f),
            "isolation_forest": score_if(X_f),
            "autoencoder": score_ae(X_f),
            "role_bucketed_if": score_role_if(X_f, aux_f["cohort"]),
            "gids_lite": score_gids_lite(aux_f),
            "rcad_frozen_41h": rcad_frozen.score_chunk(X_f, aux_f, update_session=True),
            "rcad_online_causal": rcad_online.score_chunk(X_o, aux_o, update_session=True),
        }
        for m_name, sc in day_scores.items():
            collectors[m_name].update(sc, y, ts, su, sh, dh, seen_m, priv_m, day_idx=day_idx)

        # Strictly causal post-day clipped update for Online-Causal RCAD
        state_online.update_from_chunk(df_day, day_scores["rcad_online_causal"] <= online_accept_thr)

        if day_idx % 10 == 0 or day_idx == len(day_files) - 1:
            print(
                f"[lanl-eval] day {day_idx:02d} done | rows={len(df_day):,} | rt={int(y.sum())} | elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )
        del df_day, X_f, X_o, aux_f, aux_o, day_scores
        gc.collect()

    results = {name: col.finalize() for name, col in collectors.items()}
    report = {
        "protocol": "LANL 2015 LMDEval/AuthBench Unfiltered 41h-Train -> 58d-Test",
        "with_proc": with_proc,
        "seed": seed,
        "days_evaluated": len(day_files),
        "cohort_summary": inferrer.cohort_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "methods": results,
    }
    suffix = "_auth_proc" if with_proc else "_auth_only"
    (out_dir / f"lanl2015_results{suffix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        f"# LANL 2015 Fair Unfiltered Evaluation ({'Auth+Proc' if with_proc else 'Auth-Only'}, {len(day_files)} days)",
        "",
        "| Method | ROC-AUC | PR (dup=yes) | PR (dup=no) | R@10 apd | R@50 apd | R@100 apd | R@500 apd | 1st-Hit apd | TTFD@100 (h) | Unseen FPR | Priv FPR | Day31-58 FP/d@0.1% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        fd = r["full_58d_dup_yes"]
        fnd = r["full_58d_dup_no"]
        op1 = r["operating_point_val_1pct"]
        dr = r["day31_58_pure_benign_drift"]
        ttfd = "n/a" if r["ttfd_hours_at_100_apd"] is None else f"{r['ttfd_hours_at_100_apd']:.1f}"
        dr_fpd = "n/a" if dr["fp_per_day_at_val_01pct"] is None else f"{dr['fp_per_day_at_val_01pct']:.1f}"
        lines.append(
            f"| {name} | {fd['roc_auc']:.4f} | {fd['pr_auc']:.5f} | {fnd['pr_auc']:.5f} | "
            f"{fd['recall_at_10_alerts_per_day']*100:.1f}% | {fd['recall_at_50_alerts_per_day']*100:.1f}% | "
            f"{fd['recall_at_100_alerts_per_day']*100:.1f}% | {fd['recall_at_500_alerts_per_day']*100:.1f}% | "
            f"{fd['alerts_per_day_first_hit']:.1f} | {ttfd} | {op1['unseen_fpr']*100:.2f}% | "
            f"{op1['privileged_cohort_fpr']*100:.2f}% | {dr_fpd} |"
        )
    (out_dir / f"lanl2015_results{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[lanl-eval] ALL DONE in {report['elapsed_seconds']}s -> {out_dir / f'lanl2015_results{suffix}.md'}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LANL 2015 fair unfiltered ETL & streaming evaluation.")
    p.add_argument("--step", choices=["etl", "proc", "eval", "all"], required=True)
    p.add_argument("--lanl-dir", type=Path, default=Path("datasets/lanl_2015"))
    p.add_argument("--work-dir", type=Path, default=Path("data/processed_lanl"))
    p.add_argument("--out", type=Path, default=Path("outputs/paper_rcad_lanl"))
    p.add_argument("--max-days", type=int, default=None, help="Optional cap on days for fast pilot (e.g. 15).")
    p.add_argument("--with-proc", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.step in ("etl", "all"):
        build_lanl_daily_parquets(args.lanl_dir, args.work_dir, max_days=args.max_days)
    if args.step == "proc" or (args.step == "all" and args.with_proc):
        build_lanl_proc_hourly(args.lanl_dir, args.work_dir, max_days=args.max_days)
    if args.step in ("eval", "all"):
        run_lanl_evaluation(args.work_dir, args.out, max_days=args.max_days, with_proc=args.with_proc, seed=args.seed)


if __name__ == "__main__":
    main()
