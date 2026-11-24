"""M5: Environment & spatiotemporal context trust model (shift entropy + cross-PC + IF)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from zt_engine.schema import RoleTier

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask

HOURS = 24
CONTEXT_COLUMNS: tuple[str, ...] = (
    "hour_of_day",
    "is_off_hours",
    "is_weekend",
    "host_class",
    "cross_domain_flag",
    "recent_cross_host_count",
    "log_time_gap",
    "is_sup_host",
)
TIME_PENALTY = 0.7
STRANGER_HOST_PENALTY = 0.5  # new to a host that belongs to somebody else
ADMIN_STRANGER_HOST_PENALTY = 0.1  # routine cross-machine maintenance has its own baseline
SHARED_HOST_PENALTY = 0.15  # established co-user of a shared host: mildly unusual, not suspicious
SUP_HOST_EXTRA_PENALTY = 0.4
IF_PENALTY_1PCT = 0.35
IF_PENALTY_01PCT = 0.6
IF_MAX_SAMPLES = 60_000
IF_TREES = 100
UNKNOWN_HOST_CONFIDENCE = 0.6
ADMIN = RoleTier.IT_ADMIN.value


class ContextTrustModel(BaseTrustModel):
    """Evaluates per-role shift temporal entropy, own/supervisor PC deviation, and IsolationForest."""

    model_name: str = "m5_context"

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = seed
        self.hour_prob: dict[str, np.ndarray] = {}
        self.median_surprise: dict[str, float] = {}
        self.global_hour_prob = np.full((HOURS, 2), 0.5 / HOURS)
        self.global_median_surprise = 1.0
        self.isolation_forest: IsolationForest | None = None
        self.if_q01 = -np.inf
        self.if_q001 = -np.inf

    @staticmethod
    def _matrix(df: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in CONTEXT_COLUMNS:
            values = df[col].to_numpy(dtype=np.float64) if col in df else np.zeros(len(df))
            if col == "hour_of_day":
                values = values / 23.0
            elif col == "recent_cross_host_count":
                values = np.log1p(values) / 3.0
            cols.append(values)
        return np.nan_to_num(np.stack(cols, axis=1).astype(np.float32))

    def fit(self, train_data: pd.DataFrame) -> ContextTrustModel:
        """Fit per-role shift distributions and IsolationForest on the training split (normal events)."""
        normal = train_data[normal_event_mask(train_data)]
        hour = normal["hour_of_day"].to_numpy(dtype=int)
        weekend = normal["is_weekend"].to_numpy(dtype=bool).astype(int)
        role = normal["subject_role_tier"].astype(str).to_numpy()

        def profile(mask: np.ndarray) -> tuple[np.ndarray, float]:
            counts = np.bincount(hour[mask] * 2 + weekend[mask], minlength=2 * HOURS).reshape(HOURS, 2).astype(np.float64)
            prob = (counts + 1.0) / (counts.sum() + 2 * HOURS)
            return prob, float(np.median(-np.log2(prob[hour[mask], weekend[mask]])))
        self.global_hour_prob, self.global_median_surprise = profile(np.ones(len(normal), dtype=bool))
        for tier in sorted(set(role)):
            self.hour_prob[tier], self.median_surprise[tier] = profile(role == tier)

        rows = normal if len(normal) <= IF_MAX_SAMPLES else normal.sample(IF_MAX_SAMPLES, random_state=self.seed)
        self.isolation_forest = IsolationForest(n_estimators=IF_TREES, random_state=self.seed, n_jobs=1).fit(self._matrix(rows))
        train_scores = self.isolation_forest.score_samples(self._matrix(rows))
        self.if_q01 = float(np.quantile(train_scores, 0.01))
        self.if_q001 = float(np.quantile(train_scores, 0.001))
        return self

    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        role = df["subject_role_tier"].astype(str).to_numpy()
        hour = df["hour_of_day"].to_numpy(dtype=int)
        weekend = df["is_weekend"].to_numpy(dtype=bool).astype(int)
        surprise = np.empty(len(df))
        for tier in set(role):
            mask = role == tier
            prob, median = (
                (self.hour_prob[tier], self.median_surprise[tier]) if tier in self.hour_prob else (self.global_hour_prob, self.global_median_surprise)
            )
            surprise[mask] = -np.log2(prob[hour[mask], weekend[mask]]) / max(median, 1e-6)
        # A normal hour scores ~1; an hour 4x rarer than the role's median saturates the penalty.
        time_risk = np.clip((surprise - 1.5) / 2.5, 0.0, 1.0)

        host_class = df["host_class"].fillna(0).to_numpy(dtype=int)
        sup_host = df["is_sup_host"].to_numpy(dtype=bool)
        admin = role == ADMIN
        stranger = (host_class == 3) & ~admin
        admin_stranger = (host_class == 3) & admin
        shared = host_class == 4
        host_risk = (
            np.where(stranger, STRANGER_HOST_PENALTY, 0.0)
            + np.where(admin_stranger, ADMIN_STRANGER_HOST_PENALTY, 0.0)
            + np.where(shared, SHARED_HOST_PENALTY, 0.0)
            + np.where(sup_host, SUP_HOST_EXTRA_PENALTY, 0.0)
        )
        host_risk = np.clip(host_risk, 0.0, 0.9)

        forest_scores = self.isolation_forest.score_samples(self._matrix(df))
        if_risk = np.where(forest_scores < self.if_q001, IF_PENALTY_01PCT, np.where(forest_scores < self.if_q01, IF_PENALTY_1PCT, 0.0))

        trust = (1.0 - TIME_PENALTY * time_risk) * (1.0 - host_risk) * (1.0 - if_risk)
        confidence = np.where(host_class == 0, UNKNOWN_HOST_CONFIDENCE, 0.9)
        scores = FrameScores(
            trust=trust, confidence=confidence, hard_gate=np.zeros(len(df), dtype=bool), reasons=[[] for _ in range(len(df))],
            extras={"hour_surprise_ratio": surprise, "isolation_score": forest_scores},
        )
        scores.add_reason(time_risk > 0, "m5_off_shift_hour_for_role")
        scores.add_reason(stranger, "m5_stranger_on_other_dedicated_host")
        scores.add_reason(admin_stranger, "m5_itadmin_routine_cross_machine")
        scores.add_reason(shared, "m5_shared_host")
        scores.add_reason(sup_host, "m5_supervisor_dedicated_host")
        scores.add_reason(if_risk > 0, "m5_isolation_forest_context_outlier")
        return scores
