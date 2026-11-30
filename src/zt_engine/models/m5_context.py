"""M5: Environment & spatiotemporal context trust model (shift entropy + cross-PC + IF)."""

from __future__ import annotations

from typing import Any, Mapping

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

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = seed
        self.hour_prob: dict[str, np.ndarray] = {}
        self.median_surprise: dict[str, float] = {}
        self.global_hour_prob = np.full((HOURS, 2), 0.5 / HOURS)
        self.global_median_surprise = 1.0
        self.isolation_forest: IsolationForest | None = None
        self.if_q01 = -np.inf
        self._left = None
        self.if_q001 = -np.inf

    model_name: str = "m5_context"
    STRING_COLUMNS = ("subject_role_tier",)
    INT_COLUMNS = ("hour_of_day", "host_class")
    BOOL_COLUMNS = ("is_weekend", "is_sup_host", "is_off_hours", "cross_domain_flag")
    FLOAT_COLUMNS = ("recent_cross_host_count", "log_time_gap")
    MISSING = {"host_class": 0, "hour_of_day": 12, "is_sup_host": False, "is_off_hours": False, "cross_domain_flag": False,
               "recent_cross_host_count": 0.0, "log_time_gap": 0.0, "is_weekend": False}

    @staticmethod
    def _matrix(c: Mapping[str, np.ndarray]) -> np.ndarray:
        cols = []
        for col in CONTEXT_COLUMNS:
            values = np.asarray(c[col], dtype=np.float64)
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
        if_jobs = -1 if len(rows) > 10_000 else 1
        self.isolation_forest = IsolationForest(n_estimators=IF_TREES, random_state=self.seed, n_jobs=if_jobs).fit(self._matrix(self.columns_of(rows)))
        self._pack_forest()
        train_scores = self.forest_scores(self._matrix(self.columns_of(rows)))
        self.if_q01 = float(np.quantile(train_scores, 0.01))
        self.if_q001 = float(np.quantile(train_scores, 0.001))
        return self

    def _pack_forest(self) -> None:
        """Flatten every tree of the fitted forest into offset arrays (kept for the fast scorer)."""
        from sklearn.ensemble._iforest import _average_path_length

        self._c = _average_path_length
        blocks = [t.tree_ for t in self.isolation_forest.estimators_]
        # child ids are local to each tree: shift them by the tree's offset in the flat arrays
        offsets = np.concatenate([[0], np.cumsum([b.node_count for b in blocks])[:-1]]).astype(np.int64)
        shift = np.concatenate([np.full(b.node_count, o) for b, o in zip(blocks, offsets)])
        self._left = np.concatenate([b.children_left for b in blocks])
        self._right = np.concatenate([b.children_right for b in blocks])
        self._left = np.where(self._left < 0, self._left, self._left + shift)
        self._right = np.where(self._right < 0, self._right, self._right + shift)
        self._feature = np.concatenate([b.feature for b in blocks])
        self._threshold = np.concatenate([b.threshold for b in blocks])
        self._threshold32 = self._threshold.astype(np.float32)
        self._leaf_samples = np.concatenate([b.n_node_samples for b in blocks])
        self._offsets = offsets
        self._n_trees = len(blocks)
        self._max_samples = float(self.isolation_forest.max_samples_)

    def forest_scores(self, x: np.ndarray) -> np.ndarray:
        """`IsolationForest.score_samples` without its per-call overhead (identical formula).

        All trees are walked at once, one vectorized step per tree level, which matters for the
        single-request path where sklearn's own call costs tens of milliseconds.
        """
        x = np.asarray(x, dtype=np.float32)  # the tree compares in float32, exactly like sklearn
        if len(x) > 4096 and self.isolation_forest is not None:
            return self.isolation_forest.score_samples(x)
        depths = np.zeros(len(x))
        for row in range(len(x)):
            node = self._offsets.copy()
            steps = np.zeros(self._n_trees, dtype=np.int64)
            pending = np.ones(self._n_trees, dtype=bool)
            while pending.any():
                idx = np.flatnonzero(pending)
                current = node[idx]
                goes_left = x[row, self._feature[current]] <= self._threshold32[current]
                node[idx] = np.where(goes_left, self._left[current], self._right[current])
                steps[idx] += 1
                pending[idx] = self._left[node[idx]] != -1
            # path nodes = decision steps + the leaf; sklearn adds c(n_leaf) - 1 as well
            depths[row] = (steps + 1 + self._c(self._leaf_samples[node]) - 1.0).sum()
        return -(2.0 ** (-depths / (self._n_trees * self._c([self._max_samples])[0])))

    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        role, host_class, sup_host = c["subject_role_tier"], c["host_class"], c["is_sup_host"]
        hour, weekend = c["hour_of_day"], c["is_weekend"].astype(int)
        surprise = np.empty(len(role))
        for tier in set(role):
            mask = role == tier
            prob, median = (
                (self.hour_prob[tier], self.median_surprise[tier]) if tier in self.hour_prob else (self.global_hour_prob, self.global_median_surprise)
            )
            surprise[mask] = -np.log2(prob[hour[mask], weekend[mask]]) / max(median, 1e-6)
        # A normal hour scores ~1; an hour 4x rarer than the role's median saturates the penalty.
        time_risk = np.clip((surprise - 1.5) / 2.5, 0.0, 1.0)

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

        forest_scores = self.forest_scores(self._matrix(c))
        if_risk = np.where(forest_scores < self.if_q001, IF_PENALTY_01PCT, np.where(forest_scores < self.if_q01, IF_PENALTY_1PCT, 0.0))

        trust = (1.0 - TIME_PENALTY * time_risk) * (1.0 - host_risk) * (1.0 - if_risk)
        confidence = np.where(host_class == 0, UNKNOWN_HOST_CONFIDENCE, 0.9)
        scores = FrameScores(
            trust=trust, confidence=confidence, hard_gate=np.zeros(len(role), dtype=bool), reasons=[[] for _ in range(len(role))],
            extras={"hour_surprise_ratio": surprise, "isolation_score": forest_scores},
        )
        scores.add_reason(time_risk > 0, "m5_off_shift_hour_for_role")
        scores.add_reason(stranger, "m5_stranger_on_other_dedicated_host")
        scores.add_reason(admin_stranger, "m5_itadmin_routine_cross_machine")
        scores.add_reason(shared, "m5_shared_host")
        scores.add_reason(sup_host, "m5_supervisor_dedicated_host")
        scores.add_reason(if_risk > 0, "m5_isolation_forest_context_outlier")
        return scores
