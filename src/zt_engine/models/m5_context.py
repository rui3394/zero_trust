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
IF_PENALTY_1PCT = 0.35  # only names the `m5_isolation_forest_context_outlier` reason code
IF_PENALTY_01PCT = 0.6
IF_MAX_SAMPLES = 60_000  # normal train events scored for the per-role tail references
IF_REF_POINTS = 50_000  # ... of which each reference keeps at most this many (sorted, thinned)
IF_TREES = 100
IF_MAX_SAMPLES_PER_TREE = 16_384  # deeper trees than sklearn's 256-row default
FOREST_ROWS = 262_144  # rows per pass of the forest scoring: the `(rows, features)` matrix is ~30 MB, never the whole stream
IF_MIN_ROLE_ROWS = 64  # a role with fewer train rows uses the global tail reference
IF_TAIL_START = 2.0  # below `-log10(q) = 2.0` (the 1% most isolating) a sample starts losing trust
IF_TAIL_DEPTH = 2.5  # ... down to the `IF_Q_FLOOR` quantile, where the tail depth saturates
IF_TAIL_SLOPE = 0.40  # trust = exp(-slope * depth): ~0.67 at 0.1%, ~0.45 at the floor
# (2.0, 0.40) was chosen by the Phase-2 hot calibration on the 300-user protocol: the V2.0 draft's
# (1.5, 0.75) started at 3% and cost M5 a tenth of its PR-AUC.
IF_Q_FLOOR = 1e-4
USER_SHIFT_MIN_EVENTS = 20  # users with fewer normal train events keep the pure role shift table
DEFAULT_USER_SHIFT_PRIOR = 300.0  # pseudo-count of the role table against the user's own shifts
UNKNOWN_HOST_CONFIDENCE = 0.6
ADMIN = RoleTier.IT_ADMIN.value


class ContextTrustModel(BaseTrustModel):
    """Evaluates per-role shift temporal entropy, own/supervisor PC deviation, and IsolationForest."""

    def __init__(
        self, *, seed: int = 42, max_samples: int = IF_MAX_SAMPLES_PER_TREE,
        user_shift_prior: float = DEFAULT_USER_SHIFT_PRIOR,
        tail_start: float = IF_TAIL_START, tail_slope: float = IF_TAIL_SLOPE,
    ) -> None:
        self.seed = seed
        self.max_samples = int(max_samples)
        self.user_shift_prior = float(user_shift_prior)
        self.tail_start = float(tail_start)  # `-log10(q)` where the most isolating samples start losing trust
        self.tail_slope = float(tail_slope)  # trust = exp(-tail_slope * tail depth)
        self.hour_prob: dict[str, np.ndarray] = {}
        self.median_surprise: dict[str, float] = {}
        self.user_shift: dict[str, tuple[np.ndarray, float, int]] = {}  # user -> (24x2 table, own median, n_u)
        self.global_hour_prob = np.full((HOURS, 2), 0.5 / HOURS)
        self.global_median_surprise = 1.0
        self.isolation_forest: IsolationForest | None = None
        self.if_q01 = -np.inf
        self._left = None
        self.if_q001 = -np.inf
        self.if_ref: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # role -> (sorted scores, left quantiles)
        self.if_ref_global: tuple[np.ndarray, np.ndarray] = (np.array([-np.inf, 1.0]), np.array([IF_Q_FLOOR, 1.0]))

    model_name: str = "m5_context"
    STRING_COLUMNS = ("subject_role_tier", "subject_id")
    INT_COLUMNS = ("hour_of_day", "host_class")
    BOOL_COLUMNS = ("is_weekend", "is_sup_host", "is_off_hours", "cross_domain_flag")
    FLOAT_COLUMNS = ("recent_cross_host_count", "log_time_gap")
    MISSING = {"host_class": 0, "hour_of_day": 12, "is_sup_host": False, "is_off_hours": False, "cross_domain_flag": False,
               "recent_cross_host_count": 0.0, "log_time_gap": 0.0, "is_weekend": False, "subject_id": ""}

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A checkpoint written before the continuous tail / personal shift tables existed: no user
        # tables, and a three-point tail reference built from the old two penalty thresholds.
        self.__dict__.update(state)
        self.__dict__.setdefault("user_shift", {})
        self.__dict__.setdefault("user_shift_prior", DEFAULT_USER_SHIFT_PRIOR)
        self.__dict__.setdefault("max_samples", IF_MAX_SAMPLES_PER_TREE)
        self.__dict__.setdefault("tail_start", IF_TAIL_START)  # a calibration from before the tail was configurable
        self.__dict__.setdefault("tail_slope", IF_TAIL_SLOPE)
        self.__dict__.setdefault("if_ref", {})
        self.__dict__.setdefault(
            "if_ref_global",
            (np.array([self.if_q001, self.if_q01, 1.0]), np.array([0.001, 0.01, 1.0])),
        )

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

    @staticmethod
    def _tail_reference(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sorted training scores and their left-side quantiles `rank / N` (thinned to `IF_REF_POINTS`)."""
        ordered = np.sort(np.asarray(scores, dtype=np.float64))
        ordered = ordered[:: max(1, -(-len(ordered) // IF_REF_POINTS))]
        return ordered, np.arange(1, len(ordered) + 1, dtype=np.float64) / len(ordered)

    def _tail_quantile(self, scores: np.ndarray, role: np.ndarray) -> np.ndarray:
        """Left-side quantile of each score under its role's training ECDF (global reference as fallback)."""
        quantile = np.empty(len(scores))
        for tier in set(role):
            mask = role == tier
            xs, qs = self.if_ref.get(tier, self.if_ref_global)
            quantile[mask] = np.interp(scores[mask], xs, qs)
        return np.clip(quantile, IF_Q_FLOOR, 1.0)

    def fit(self, train_data: pd.DataFrame) -> ContextTrustModel:
        """Fit per-role / per-user shift distributions and the IsolationForest on the training split."""
        normal = train_data[normal_event_mask(train_data)]
        hour = normal["hour_of_day"].to_numpy(dtype=int)
        weekend = normal["is_weekend"].to_numpy(dtype=bool).astype(int)
        role = normal["subject_role_tier"].astype(str).to_numpy()

        def profile(rows: np.ndarray) -> tuple[np.ndarray, float]:
            counts = np.bincount(hour[rows] * 2 + weekend[rows], minlength=2 * HOURS).reshape(HOURS, 2).astype(np.float64)
            prob = (counts + 1.0) / (counts.sum() + 2 * HOURS)
            return prob, float(np.median(-np.log2(prob[hour[rows], weekend[rows]])))

        self.global_hour_prob, self.global_median_surprise = profile(np.arange(len(normal)))
        for tier in sorted(set(role)):
            self.hour_prob[tier], self.median_surprise[tier] = profile(np.flatnonzero(role == tier))

        # Personal shift tables: a user with enough train events gets a table of their own, which
        # the scorer shrinks toward the role table with `lam_u = n_u / (n_u + user_shift_prior)`.
        self.user_shift = {}
        subject = normal["subject_id"].astype(str).to_numpy()
        if self.user_shift_prior > 0.0:
            order = np.argsort(subject, kind="stable")
            who = subject[order]
            starts = np.flatnonzero(np.r_[True, who[1:] != who[:-1]])
            for a, b in zip(starts, np.r_[starts[1:], len(order)]):
                if b - a >= USER_SHIFT_MIN_EVENTS:
                    prob, median = profile(order[a:b])
                    self.user_shift[str(who[a])] = (prob, median, int(b - a))

        rows = normal if len(normal) <= IF_MAX_SAMPLES else normal.sample(IF_MAX_SAMPLES, random_state=self.seed)
        if_jobs = -1 if len(rows) > 10_000 else 1
        psi = int(min(self.max_samples, len(rows)))
        self.isolation_forest = IsolationForest(
            n_estimators=IF_TREES, max_samples=psi, random_state=self.seed, n_jobs=if_jobs
        ).fit(self._matrix(self.columns_of(rows)))
        self._pack_forest()
        train_scores = self.forest_scores(self._matrix(self.columns_of(rows)))
        self.if_q01 = float(np.quantile(train_scores, 0.01))
        self.if_q001 = float(np.quantile(train_scores, 0.001))
        # Per-role tail references over the same scored training events.
        role_rows = rows["subject_role_tier"].astype(str).to_numpy()
        self.if_ref = {
            tier: self._tail_reference(train_scores[role_rows == tier])
            for tier in sorted(set(role_rows)) if int((role_rows == tier).sum()) >= IF_MIN_ROLE_ROWS
        }
        self.if_ref_global = self._tail_reference(train_scores)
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

    def forest_scores_in_passes(self, c: Mapping[str, np.ndarray], *, rows: int = FOREST_ROWS) -> np.ndarray:
        """`forest_scores(_matrix(c))` in passes of `rows` rows.

        Identical values: a sample's path through a tree and the per-tree accumulation of its depth
        depend on nothing but the sample itself, so the passes only bound the feature matrix. A
        frame is scored by sklearn above 4,096 rows and by the per-request walk below, so the last
        pass is never allowed to be a short remainder: every pass takes the path the whole frame takes.
        """
        n = len(c["subject_role_tier"])
        rows = max(int(rows), 4097)  # never a pass small enough to take the other scoring path
        bounds = [*range(0, n, rows), n]
        if len(bounds) > 2 and n - bounds[-2] <= 4096:
            del bounds[-2]  # merge the remainder into the pass before it
        out = np.empty(n, dtype=np.float64)
        for start, stop in zip(bounds, bounds[1:]):
            out[start:stop] = self.forest_scores(self._matrix({col: c[col][start:stop] for col in CONTEXT_COLUMNS}))
        return out

    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        role, host_class, sup_host = c["subject_role_tier"], c["host_class"], c["is_sup_host"]
        hour, weekend, subject = c["hour_of_day"], c["is_weekend"].astype(int), c["subject_id"]
        surprise = np.empty(len(role))
        for tier in set(role):
            mask = role == tier
            prob, median = (
                (self.hour_prob[tier], self.median_surprise[tier]) if tier in self.hour_prob else (self.global_hour_prob, self.global_median_surprise)
            )
            rows = np.flatnonzero(mask)
            surprise[rows] = -np.log2(prob[hour[rows], weekend[rows]]) / max(median, 1e-6)
            # Users with a personal table: Dirichlet-multinomial style shrinkage toward the role
            # table. Unseen users (and users with too little history) keep the pure role table.
            personal = np.array([subject[i] in self.user_shift for i in rows])
            if not personal.any():
                continue
            mine = rows[personal]
            order = np.argsort(subject[mine], kind="stable")
            who = subject[mine][order]
            starts = np.flatnonzero(np.r_[True, who[1:] != who[:-1]])
            lam = np.empty(len(mine))
            own_prob = np.empty(len(mine))
            own_median = np.empty(len(mine))
            for a, b in zip(starts, np.r_[starts[1:], len(order)]):
                at = order[a:b]
                table, table_median, n_u = self.user_shift[str(who[a])]
                lam[at] = n_u / (n_u + self.user_shift_prior)
                own_prob[at] = table[hour[mine][at], weekend[mine][at]]
                own_median[at] = table_median
            shrunk_median = np.maximum(lam * own_median + (1.0 - lam) * median, 0.75 * median)
            surprise[mine] = -np.log2(
                lam * own_prob + (1.0 - lam) * prob[hour[mine], weekend[mine]]
            ) / np.maximum(shrunk_median, 1e-6)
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

        # Continuous tail: the sample's left quantile under its role's training ECDF, so a sample
        # as isolating as the top 0.1% loses about as much trust as the old two-step penalty did.
        forest_scores = self.forest_scores_in_passes(c)
        quantile = self._tail_quantile(forest_scores, role)
        tail_depth = np.clip(-np.log10(quantile) - self.tail_start, 0.0, IF_TAIL_DEPTH)
        if_trust = np.exp(-self.tail_slope * tail_depth)

        trust = (1.0 - TIME_PENALTY * time_risk) * (1.0 - host_risk) * if_trust
        confidence = np.where(host_class == 0, UNKNOWN_HOST_CONFIDENCE, 0.9)
        scores = FrameScores(
            trust=trust, confidence=confidence, hard_gate=np.zeros(len(role), dtype=bool),
            extras={"hour_surprise_ratio": surprise, "isolation_score": forest_scores, "tail_quantile": quantile},
        )
        scores.add_reason(time_risk > 0, "m5_off_shift_hour_for_role")
        scores.add_reason(stranger, "m5_stranger_on_other_dedicated_host")
        scores.add_reason(admin_stranger, "m5_itadmin_routine_cross_machine")
        scores.add_reason(shared, "m5_shared_host")
        scores.add_reason(sup_host, "m5_supervisor_dedicated_host")
        scores.add_reason(forest_scores < self.if_q01, "m5_isolation_forest_context_outlier")
        return scores
