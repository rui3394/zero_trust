"""M6: role-conditioned joint isolation (the second-order, cross-dimension channel).

M1..M5 each collapse an event to one scalar before fusion, so a configuration that is unremarkable
in every single dimension (a routine off-hours logon, a routine removable-media mount, a routine
file read - by an account that is not on the LDAP roster) is never seen as a whole. M6 is the joint
view: it asks how easily the *whole configuration* isolates among the subject's role peers, from

* a tabular block built from strictly causal context: spatio-temporal topology, identity /
  peripheral / export flags, the ordinal sensitivity, a one-hot of the training actions, and the
  periodic / rate / host-share columns,
* a fixed 8-dimensional orthogonal projection of M3's strictly causal hidden state.

The forests are fitted per role bucket (`ITAdmin` on its own when it has enough train rows,
everybody else in a shared bucket). By default a bucket forest is 128 axis-aligned trees on the
full block; `use_random_proj` swaps 32 of them for oblique trees on frozen random projections of
the dense subspace (kept for the paper's ablation: no gain over the axis-aligned forest on three
seeds, and a slower single request). Either way the trees are flattened into one packed forest so
that a single request is a single vectorized walk.

Anti-leakage contract (asserted at import time)
-----------------------------------------------
* reads no `eval_*` column, no cheat keyword, and never the device / Wazuh alert channel;
* never reads the M3 scalar scores (`m3_nll_ratio` / `m3_dev_ratio`): only its causal state vector;
* every tabular input is produced by the strictly causal context stage, so step `t` is a function
  of steps `<= t` only.

Batch / single-request parity
-----------------------------
Every arithmetic step here is invariant to the number of rows it is applied to (elementwise numpy,
`einsum` without BLAS, per-row reductions and a tree walk that treats rows independently), so the
batch scorer and `score_row` agree bit for bit on identical inputs. The only input that can differ
between the two paths is the M3 state itself (float32 accumulation in the GRU), which is why the
projected-state columns are snapped to a fixed grid in both paths: an isolation tree is a step
function, and a `1e-7` difference on either side of a split threshold would change the score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask
from zt_engine.schema import RoleTier, find_leaking_columns

# Anti-leakage guard: validated at import time so a renamed column can never smuggle `eval_*`,
# cheat words or the device / Wazuh alert channel into the joint channel.
M6_RAW_INPUT_COLUMNS: tuple[str, ...] = (
    "is_off_hours",
    "is_weekend",
    "host_class",
    "is_sup_host",
    "cross_domain_flag",
    "subject_ldap_active",
    "session_user_mismatch",
    "usb_mounted",
    "exfil_channel_flag",
    "asset_sensitivity",
    "action_canonical",
    "hour_of_day",
    "log_time_gap",
    "recent_cross_host_count",
    "recent_usb_count_24h",
    "recent_usb_count_7d",
    "host_user_cum_share",
    "subject_role_tier",
)
assert find_leaking_columns(M6_RAW_INPUT_COLUMNS, allow_device_alert_level=False) == [], M6_RAW_INPUT_COLUMNS
assert not {"device_alert_level", "m3_nll_ratio", "m3_dev_ratio"} & set(M6_RAW_INPUT_COLUMNS)

ADMIN = RoleTier.IT_ADMIN.value
NON_ADMIN_ROLES: tuple[str, ...] = tuple(tier.value for tier in RoleTier if tier.value != ADMIN)
ITADMIN_BUCKET, NONADMIN_BUCKET = "ITAdmin", "Non-Admin"
ITADMIN_MIN_ROWS = 200  # fewer normal train rows than this: ITAdmin shares the Non-Admin forest
MIN_BUCKET_ROWS = 8  # below this a bucket gets no forest at all (trust stays neutral)

HOURS = 24
STATE_DIM = 8  # orthogonal projection of the M3 hidden state
PROJECTION_SEED = 77  # `seed + PROJECTION_SEED`: the state projection
NET_SEED_STRIDE = 101  # `seed + NET_SEED_STRIDE * group`: each projection network
JITTER_SEED = 1313  # `seed + JITTER_SEED`: train-time jitter of the projected-state columns
NET_HIDDEN, NET_OUTPUT = 24, 12
LEAKY_SLOPE = 0.2
LAYER_NORM_EPS = 1e-5
STD_FLOOR = 0.30  # bounded standardization: a column is never scaled below this
CLIP = 6.0
JITTER_STD = 1e-3  # train-time-only jitter on the projected-state columns (never at scoring)
STATE_GRID = 32.0  # levels per unit the projected-state columns are snapped to (0 = off)
FIT_POOL_FACTOR = 8  # rows per bucket offered to the forests = FIT_POOL_FACTOR * max_samples (RAM guard)
WALK_ROWS = 8192  # rows per chunk of the grouped batch walk
WALK_GROUP_TREES = 8  # trees walked together per step of the batch path
WALK_WIDE_ROWS = 256  # up to this many rows, every tree is walked together (the single-request path)
SCORE_ROWS = 262_144  # rows per scoring pass (block, projections and path lengths are per-row)
DEFAULT_RAW_TREES = 96
DEFAULT_PROJ_GROUPS = 4
DEFAULT_TREES_PER_PROJ = 8
DEFAULT_MAX_SAMPLES = 16_384
TAIL_START = 1.3  # below `-log10(q) = 1.3` (the ~5% most isolating) a sample starts losing trust
TAIL_DEPTH = 2.7  # ... down to the `QUANTILE_FLOOR` quantile, where the tail depth saturates
TAIL_SLOPE = 0.85
QUANTILE_FLOOR = 1e-4
MIN_ROLE_ROWS = 64  # a role with fewer reference rows uses the bucket-wide tail reference
REF_POINTS = 50_000  # training scores kept per bucket for the tail references
SEEN_ACTION_CONFIDENCE = 0.80
UNSEEN_ACTION_CONFIDENCE = 0.25  # an action never seen in training: the one-hot block is empty

# Tabular block layout: 8 topology | 4 identity / peripheral / export | 1 sensitivity | actions | 7 continuous.
TOPOLOGY_COLS, IDENTITY_COLS, SENSITIVITY_COL, CONTINUOUS_COLS = 8, 4, 12, 7

_ANGLE = 2.0 * np.pi * np.arange(HOURS, dtype=np.float64) / HOURS
_SIN, _COS = np.sin(_ANGLE), np.cos(_ANGLE)  # exact lookups: no transcendental on the scoring path
_LOG1P = np.log1p(np.arange(4096, dtype=np.float64))  # `log1p` of every count below 4096


def _log1p(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    whole = (values >= 0.0) & (values < len(_LOG1P) - 1) & (values == np.floor(values))
    return np.where(whole, _LOG1P[np.clip(values, 0, len(_LOG1P) - 1).astype(np.int64)], np.log1p(values))


def _log1p_scalar(value: float) -> float:
    """`_log1p` of one count: the same lookup table, the same `np.log1p` otherwise."""
    value = float(value)
    if 0.0 <= value < len(_LOG1P) - 1 and value == np.floor(value):
        return float(_LOG1P[int(value)])
    return float(np.log1p(value))


def _orthogonal(rng: np.random.RandomState, rows: int, cols: int) -> np.ndarray:
    """`rows x cols` with orthonormal columns (orthonormal rows when wide), from the QR of a Gaussian."""
    if rows >= cols:
        return np.linalg.qr(rng.normal(size=(rows, rows)))[0][:, :cols]
    return np.linalg.qr(rng.normal(size=(cols, cols)))[0][:, :rows].T


def _tail_reference(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted training scores and their left-side quantiles `rank / N`."""
    ordered = np.sort(np.asarray(scores, dtype=np.float64))
    return ordered, np.arange(1, len(ordered) + 1, dtype=np.float64) / len(ordered)


@dataclass(frozen=True)
class _PackedForest:
    """Every tree of one bucket flattened into offset-indexed arrays (a leaf links to itself)."""

    children: np.ndarray  # int32, `[right, left]` per node; sub-forest ids already shifted
    feature: np.ndarray  # int16 feature index per node (projection columns carry their offset)
    threshold: np.ndarray  # float64 split threshold per node, exactly as sklearn stores it
    depth: np.ndarray  # int8: edges between the node and its root
    leaf_samples: np.ndarray  # int32 training samples in the node (`max_samples` may exceed 32768)
    roots: np.ndarray  # int32 root node of every tree
    tree_depth: np.ndarray  # int8: deepest node of every tree
    max_depth: int
    path_length: np.ndarray  # float64 `c(n)` for `n = 1 .. psi`, indexed by `leaf_samples - 1`
    norm: float  # `n_trees * c(psi)`


def _pack_trees(trees: list[Any], feature_offsets: list[int], psi: int) -> _PackedForest:
    """Flatten fitted sklearn estimators into one `_PackedForest` (child ids shifted by the tree offset)."""
    blocks = [tree.tree_ for tree in trees]
    sizes = [block.node_count for block in blocks]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    shift = np.concatenate([np.full(size, offset) for size, offset in zip(sizes, offsets)])
    left = np.concatenate([block.children_left for block in blocks])
    right = np.concatenate([block.children_right for block in blocks])
    leaf = left < 0
    own = np.arange(len(left), dtype=np.int64)
    left = np.where(leaf, own, left + shift)
    right = np.where(leaf, own, right + shift)  # leaves self-loop: the walk needs no pending mask
    children = np.empty(2 * len(left), dtype=np.int32)
    # `[right, left]` per node, so that `children[2 * node + goes_left]` is the branch taken.
    children[0::2], children[1::2] = right, left
    feature = np.concatenate(
        [block.feature.astype(np.int64) + offset for block, offset in zip(blocks, feature_offsets)]
    ).astype(np.int16)
    depth = np.zeros(len(left), dtype=np.int8)
    frontier, level = offsets, 0
    while len(frontier):
        reached = np.concatenate([left[frontier], right[frontier]])  # every child, leaves included
        depth[reached] = level + 1  # a leaf's path length is its own depth plus c(its samples)
        frontier = reached[~leaf[reached]]
        level += 1
    path_length = _average_path_length(np.arange(1, psi + 1, dtype=np.float64))
    return _PackedForest(
        children=children,
        feature=feature,
        threshold=np.concatenate([block.threshold for block in blocks]),  # float64: sklearn's own comparison
        depth=depth,
        leaf_samples=np.concatenate([block.n_node_samples for block in blocks]).astype(np.int32),
        roots=offsets.astype(np.int32),
        tree_depth=np.maximum.reduceat(depth.astype(np.int64), offsets).astype(np.int8),
        max_depth=int(depth.max()),
        path_length=path_length,
        norm=float(len(trees) * path_length[psi - 1]),
    )


def _walk(forest: _PackedForest, x: np.ndarray) -> np.ndarray:
    """`IsolationForest.score_samples` of a packed forest: `-2 ** (-mean path length / c(psi))`.

    The float32 feature is compared with the float64 threshold exactly as sklearn does it (the
    comparison is made in float64). A row's path lengths never depend on the other rows it is
    scored with, so the batch scorer and the single-request path (one row) agree bit for bit.

    Few rows (the single-request path): every tree is walked at once. Large batches: trees are
    walked `WALK_GROUP_TREES` at a time, which keeps every gather inside a small, cache-resident
    part of the forest and is about twice as fast as the all-trees layout. Path lengths are summed
    per row inside each chunk of rows, so no `(rows, trees)` matrix ever spans the whole frame; each
    row is summed over the same `trees` entries in the same order whatever the chunk size.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, width = x.shape
    trees = len(forest.roots)
    group = trees if n <= WALK_WIDE_ROWS else WALK_GROUP_TREES
    chunk = n if n <= WALK_WIDE_ROWS else WALK_ROWS
    total = np.empty(n, dtype=np.float64)
    rows = np.arange(min(n, chunk), dtype=np.int64)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        flat = x[start:stop].ravel()
        base = (rows[: stop - start] * width)[:, None]
        lengths = np.empty((stop - start, trees), dtype=np.float64)
        for first in range(0, trees, group):
            last = min(first + group, trees)
            node = np.tile(forest.roots[first:last], (stop - start, 1))
            for _ in range(int(forest.tree_depth[first:last].max())):
                # float32 <= float64: numpy promotes the feature to float64 for every comparison
                goes_left = flat[base + forest.feature[node]] <= forest.threshold[node]
                node = forest.children[2 * node + goes_left]
            lengths[:, first:last] = forest.depth[node] + forest.path_length[forest.leaf_samples[node] - 1]
        total[start:stop] = lengths.sum(axis=1)
    return -(2.0 ** (-total / forest.norm))


@dataclass
class _Bucket:
    """One role bucket: its standardization, its projection networks, its packed forest and tails."""

    name: str
    with_role: bool  # the Non-Admin block ends with the non-admin role one-hot
    mean: np.ndarray
    scale: np.ndarray
    state_cols: np.ndarray  # indices of the 8 projected-state columns
    dense_cols: np.ndarray  # the 16 continuous columns the projection networks read
    net_w1: np.ndarray | None  # (groups, 16, 24)
    net_w2: np.ndarray | None  # (groups, 24, 12)
    forest: _PackedForest | None
    tail: dict[str, tuple[np.ndarray, np.ndarray]]  # role -> (sorted train scores, left quantiles)
    tail_global: tuple[np.ndarray, np.ndarray]


class JointIsolationModel(BaseTrustModel):
    """Role-conditioned hybrid joint isolation over the causal context block and the M3 state."""

    model_name: str = "m6_joint"
    STRING_COLUMNS = ("subject_role_tier", "action_canonical")
    BOOL_COLUMNS = (
        "is_off_hours", "is_weekend", "is_sup_host", "cross_domain_flag",
        "subject_ldap_active", "session_user_mismatch", "usb_mounted", "exfil_channel_flag",
    )
    INT_COLUMNS = ("host_class", "asset_sensitivity", "hour_of_day")
    FLOAT_COLUMNS = (
        "log_time_gap", "recent_cross_host_count", "recent_usb_count_24h", "recent_usb_count_7d", "host_user_cum_share",
    )
    MISSING = {
        "is_off_hours": False, "is_weekend": False, "is_sup_host": False, "cross_domain_flag": False,
        "subject_ldap_active": True, "session_user_mismatch": False, "usb_mounted": False, "exfil_channel_flag": False,
        "host_class": 0, "asset_sensitivity": 3, "hour_of_day": 12, "log_time_gap": 0.0, "recent_cross_host_count": 0.0,
        "recent_usb_count_24h": 0.0, "recent_usb_count_7d": 0.0, "host_user_cum_share": 0.0,
    }

    def __init__(
        self,
        *,
        seed: int = 42,
        use_random_proj: bool = False,
        n_raw_trees: int = DEFAULT_RAW_TREES,
        n_proj_groups: int = DEFAULT_PROJ_GROUPS,
        trees_per_proj: int = DEFAULT_TREES_PER_PROJ,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        state_grid: float = STATE_GRID,
    ) -> None:
        self.seed = int(seed)
        self.use_random_proj = bool(use_random_proj)
        self.n_raw_trees = int(n_raw_trees)
        self.n_proj_groups = int(n_proj_groups)
        self.trees_per_proj = int(trees_per_proj)
        self.max_samples = int(max_samples)
        self.state_grid = float(state_grid)
        self.train_actions: list[str] = []
        self.state_proj: np.ndarray | None = None  # (hidden_dim, 8) column-orthonormal
        self.shared_bucket = False  # True: ITAdmin had too few train rows for a forest of its own
        self.buckets: dict[str, _Bucket] = {}
        self.fit_log: dict[str, Any] = {}

    @property
    def n_trees(self) -> int:
        """Trees per bucket: with the hybrid on, `n_raw_trees` axis-aligned + the oblique trees;
        with it off (the pure raw-feature ablation), the same total of axis-aligned trees."""
        return self.n_raw_trees + self.n_proj_groups * self.trees_per_proj

    # ------------------------------------------------------------------ features
    def _tabular(self, c: Mapping[str, np.ndarray], *, with_role: bool) -> np.ndarray:
        """The raw tabular block (unstandardized), in a fixed column order shared by both role buckets."""
        host = c["host_class"].astype(np.float64)
        hour = np.clip(c["hour_of_day"], 0, HOURS - 1)
        action, role = c["action_canonical"], c["subject_role_tier"]
        columns: list[np.ndarray] = [
            c["is_off_hours"], c["is_weekend"], host == 1, host == 2, host == 3, host == 4, c["is_sup_host"],
            c["cross_domain_flag"],
            ~c["subject_ldap_active"], c["session_user_mismatch"], c["usb_mounted"], c["exfil_channel_flag"],
            (3.0 - np.clip(c["asset_sensitivity"].astype(np.float64), 1.0, 3.0)) / 2.0,
            *[(action == name) for name in self.train_actions],
            _SIN[hour], _COS[hour], c["log_time_gap"], _log1p(c["recent_cross_host_count"]),
            _log1p(c["recent_usb_count_24h"]), _log1p(c["recent_usb_count_7d"]), c["host_user_cum_share"],
        ]
        if with_role:
            columns += [(role == name) for name in NON_ADMIN_ROLES]
        return np.column_stack([np.asarray(column, dtype=np.float64) for column in columns])

    def _tabular_row(self, c: Mapping[str, np.ndarray], *, with_role: bool) -> np.ndarray:
        """`_tabular` of a single request: the same numbers, scalar arithmetic instead of ~80 array calls."""

        def flag(name: str, *, invert: bool = False) -> float:
            return 1.0 if bool(c[name][0]) != invert else 0.0

        host = float(c["host_class"][0])
        hour = min(max(int(c["hour_of_day"][0]), 0), HOURS - 1)
        action, role = c["action_canonical"][0], c["subject_role_tier"][0]
        row = [
            flag("is_off_hours"), flag("is_weekend"),
            *(1.0 if host == level else 0.0 for level in (1, 2, 3, 4)),
            flag("is_sup_host"), flag("cross_domain_flag"), flag("subject_ldap_active", invert=True),
            flag("session_user_mismatch"), flag("usb_mounted"), flag("exfil_channel_flag"),
            (3.0 - min(max(float(c["asset_sensitivity"][0]), 1.0), 3.0)) / 2.0,
            *(1.0 if action == name else 0.0 for name in self.train_actions),
            _SIN[hour], _COS[hour], float(c["log_time_gap"][0]),
            _log1p_scalar(c["recent_cross_host_count"][0]), _log1p_scalar(c["recent_usb_count_24h"][0]),
            _log1p_scalar(c["recent_usb_count_7d"][0]), float(c["host_user_cum_share"][0]),
        ]
        if with_role:
            row += [1.0 if role == name else 0.0 for name in NON_ADMIN_ROLES]
        return np.array([row], dtype=np.float64)

    def _state_columns(self, state_vec: np.ndarray | None, n: int) -> np.ndarray:
        """The 8-dimensional projection `state_vec @ P` of the causal M3 state (zeros without a state)."""
        if state_vec is None or self.state_proj is None:
            return np.zeros((n, STATE_DIM), dtype=np.float64)
        # `einsum` without BLAS: the result of a row does not depend on the number of rows.
        return np.einsum("ij,jk->ik", np.asarray(state_vec, dtype=np.float64), self.state_proj, optimize=False)

    @staticmethod
    def _propagate(dense: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
        """Frozen 2-layer projection net: `W1 -> LeakyReLU(0.2) -> W2 -> per-sample LayerNorm`."""
        hidden = np.einsum("ik,kj->ij", dense, w1, optimize=False)
        hidden = np.where(hidden > 0.0, hidden, LEAKY_SLOPE * hidden)
        out = np.einsum("ik,kj->ij", hidden, w2, optimize=False)
        centered = out - out.mean(axis=1, keepdims=True)
        return centered / np.sqrt((centered * centered).mean(axis=1, keepdims=True) + LAYER_NORM_EPS)

    def _block(
        self, c: Mapping[str, np.ndarray], state_vec: np.ndarray | None, bucket: _Bucket
    ) -> np.ndarray:
        """Bounded-standardized feature block of a bucket, with its projection columns appended."""
        n = len(c["subject_role_tier"])
        tabular = self._tabular_row(c, with_role=bucket.with_role) if n == 1 else self._tabular(c, with_role=bucket.with_role)
        raw = np.concatenate([tabular, self._state_columns(state_vec, n)], axis=1)
        block = np.clip((raw - bucket.mean) / bucket.scale, -CLIP, CLIP)
        if self.state_grid > 0.0:
            # Snap the projected-state columns to a fixed grid: an isolation tree is a step function,
            # so a `1e-7` state difference across a split threshold would change the score.
            block[:, bucket.state_cols] = np.round(block[:, bucket.state_cols] * self.state_grid) / self.state_grid
        if bucket.net_w1 is None:
            return block
        dense = block[:, bucket.dense_cols]
        return np.concatenate([block] + [self._propagate(dense, w1, w2) for w1, w2 in zip(bucket.net_w1, bucket.net_w2)], axis=1)

    # ------------------------------------------------------------------ training
    def fit(self, train_data: pd.DataFrame, state_vec: np.ndarray | None = None) -> JointIsolationModel:
        """Fit the role-bucket hybrid forests and their tail references on the train split (normal events).

        `state_vec` is M3's strictly causal `(n, hidden_dim)` state of `train_data`, aligned by row.
        """
        usable = normal_event_mask(train_data)
        c = {key: values[usable] for key, values in self.columns_of(train_data).items()}
        states = None if state_vec is None else np.asarray(state_vec, dtype=np.float32)[np.flatnonzero(usable)]
        role = c["subject_role_tier"]
        self.train_actions = sorted(set(c["action_canonical"]))
        hidden_dim = STATE_DIM if states is None else states.shape[1]
        self.state_proj = _orthogonal(np.random.RandomState(self.seed + PROJECTION_SEED), hidden_dim, STATE_DIM)
        admin = role == ADMIN
        self.shared_bucket = int(admin.sum()) < ITADMIN_MIN_ROWS
        plans = [(NONADMIN_BUCKET, ~admin if not self.shared_bucket else np.ones(len(role), dtype=bool))]
        if not self.shared_bucket:
            plans.append((ITADMIN_BUCKET, admin))
        self.buckets, self.fit_log = {}, {}
        for name, mask in plans:
            self.buckets[name] = self._fit_bucket(
                name, {key: values[mask] for key, values in c.items()}, None if states is None else states[mask],
                with_role=name == NONADMIN_BUCKET,
            )
        return self

    def _fit_bucket(self, name: str, c: Mapping[str, np.ndarray], states: np.ndarray | None, *, with_role: bool) -> _Bucket:
        n = len(c["subject_role_tier"])
        width = self._tabular({key: values[:2] for key, values in c.items()}, with_role=with_role).shape[1] + STATE_DIM
        first_continuous = TOPOLOGY_COLS + IDENTITY_COLS + 1 + len(self.train_actions)
        state_cols = np.arange(width - STATE_DIM, width)
        # 8 projected-state + 7 continuous + the ordinal sensitivity: the dense subspace of the nets.
        dense_cols = np.concatenate([state_cols, np.arange(first_continuous, first_continuous + CONTINUOUS_COLS), [SENSITIVITY_COL]])
        nets = None
        if self.use_random_proj:
            nets = [
                (
                    _orthogonal(np.random.RandomState(self.seed + NET_SEED_STRIDE * group), len(dense_cols), NET_HIDDEN),
                    _orthogonal(np.random.RandomState(self.seed + NET_SEED_STRIDE * group + 1), NET_HIDDEN, NET_OUTPUT),
                )
                for group in range(self.n_proj_groups)
            ]
        raw = np.concatenate([self._tabular(c, with_role=with_role), self._state_columns(states, n)], axis=1)
        bucket = _Bucket(
            name=name, with_role=with_role, mean=raw.mean(axis=0), scale=np.maximum(raw.std(axis=0), STD_FLOOR),
            state_cols=state_cols, dense_cols=dense_cols,
            net_w1=None if nets is None else np.stack([w1 for w1, _ in nets]),
            net_w2=None if nets is None else np.stack([w2 for _, w2 in nets]),
            forest=None, tail={}, tail_global=(np.array([-np.inf, 1.0]), np.array([QUANTILE_FLOOR, 1.0])),
        )
        del raw
        log: dict[str, Any] = {"rows": int(n), "shared": self.shared_bucket}
        if n < MIN_BUCKET_ROWS:
            self.fit_log[name] = log  # nothing to isolate: every event of this bucket stays neutral
            return bucket

        psi = int(min(self.max_samples, n))
        rng = np.random.RandomState(self.seed + JITTER_SEED)
        pool = np.arange(n)
        if n > FIT_POOL_FACTOR * psi:  # every tree still draws its own `psi` rows uniformly
            pool = np.sort(rng.choice(n, FIT_POOL_FACTOR * psi, replace=False))
        # Only the pooled rows are standardized and projected: the block of every row would be an
        # `n x (width + 4 * NET_OUTPUT)` float64 array, 90% of which no tree ever sees.
        fit_block = self._block(
            {key: values[pool] for key, values in c.items()}, None if states is None else states[pool], bucket
        )
        if self.state_grid <= 0.0:
            # No grid to absorb M3's float32 state noise: jitter the projected-state columns instead
            # (fit only, never at scoring).
            fit_block[:, state_cols] += rng.normal(0.0, JITTER_STD, size=(len(pool), STATE_DIM))
        jobs = -1 if psi >= 4096 else 1
        n_raw = self.n_raw_trees if self.use_random_proj else self.n_trees
        estimators = list(
            IsolationForest(n_estimators=n_raw, max_samples=psi, random_state=self.seed, n_jobs=jobs)
            .fit(fit_block[:, :width].astype(np.float32)).estimators_
        )
        offsets = [0] * n_raw
        if nets is not None:
            dense = fit_block[:, dense_cols]
            for group, (w1, w2) in enumerate(nets):
                projected = self._propagate(dense, w1, w2).astype(np.float32)
                # A seed of its own per group: otherwise every group draws the same row subsamples.
                estimators += IsolationForest(
                    n_estimators=self.trees_per_proj, max_samples=psi,
                    random_state=self.seed + NET_SEED_STRIDE * (group + 1), n_jobs=jobs,
                ).fit(projected).estimators_
                offsets += [width + NET_OUTPUT * group] * self.trees_per_proj
        bucket.forest = _pack_trees(estimators, offsets, psi)

        # Tail references: left quantiles of the training scores. ITAdmin is calibrated on its own
        # bucket; the shared bucket adds a table per non-admin role, with the bucket-wide fallback.
        reference = np.sort(rng.choice(n, min(n, REF_POINTS), replace=False))
        scores = _walk(bucket.forest, self._block({key: values[reference] for key, values in c.items()}, None if states is None else states[reference], bucket))
        roles = c["subject_role_tier"][reference]
        bucket.tail = {
            tier: _tail_reference(scores[roles == tier])
            for tier in (sorted(set(roles)) if with_role else []) if int((roles == tier).sum()) >= MIN_ROLE_ROWS
        }
        bucket.tail_global = _tail_reference(scores)
        log.update({"max_samples": psi, "trees": len(estimators), "raw_trees": n_raw, "oblique_trees": len(estimators) - n_raw,
                    "fit_rows": int(len(pool)), "reference_rows": int(len(reference)), "roles_with_own_tail": sorted(bucket.tail),
                    "forest_nodes": int(len(bucket.forest.feature)), "forest_max_depth": bucket.forest.max_depth})
        self.fit_log[name] = log
        return bucket

    # ------------------------------------------------------------------ scoring
    def _assignments(self, role: np.ndarray) -> list[tuple[_Bucket, np.ndarray]]:
        """`(bucket, row indices)` for every event: ITAdmin goes to its own forest when one exists."""
        admin = role == ADMIN
        plans = [(NONADMIN_BUCKET, ~admin), (ITADMIN_BUCKET, admin)]
        if self.shared_bucket:
            plans = [(NONADMIN_BUCKET, np.ones(len(role), dtype=bool))]
        out = []
        for name, mask in plans:
            bucket = self.buckets.get(name)
            if bucket is None:  # no such role in training: fall back to the bucket that was fitted
                bucket = next(iter(self.buckets.values()))
            rows = np.flatnonzero(mask)
            if len(rows):
                out.append((bucket, rows))
        return out

    def score_columns(self, c: Mapping[str, np.ndarray], state_vec: np.ndarray | None = None) -> FrameScores:
        role = c["subject_role_tier"]
        n = len(role)
        score = np.zeros(n, dtype=np.float64)
        quantile = np.ones(n, dtype=np.float64)
        for bucket, rows in self._assignments(role):
            if bucket.forest is None:
                continue
            roles = role[rows]
            # Standardization, the projection nets (per-sample LayerNorm) and the tree walk are all
            # per-row, so the frame is scored in passes of `SCORE_ROWS` rows: the float64 block, its
            # projections and the path lengths never exist for the whole frame at once.
            for start in range(0, len(rows), SCORE_ROWS):
                part = rows[start : start + SCORE_ROWS]
                whole = len(rows) == n and len(part) == n  # the bucket is the frame (one request): no copy
                columns = c if whole else {key: values[part] for key, values in c.items()}
                states = None if state_vec is None else (state_vec if whole else state_vec[part])
                score[part] = _walk(bucket.forest, self._block(columns, states, bucket))
            for tier in sorted(set(roles)):
                at = rows[roles == tier]
                xs, qs = bucket.tail.get(tier, bucket.tail_global)
                quantile[at] = np.interp(score[at], xs, qs)
        quantile = np.clip(quantile, QUANTILE_FLOOR, 1.0)
        tail_depth = np.clip(-np.log10(quantile) - TAIL_START, 0.0, TAIL_DEPTH)
        trust = np.exp(-TAIL_SLOPE * tail_depth)
        unseen = ~np.isin(c["action_canonical"], self.train_actions)
        confidence = np.where(unseen, UNSEEN_ACTION_CONFIDENCE, SEEN_ACTION_CONFIDENCE)
        scores = FrameScores(
            trust=trust, confidence=confidence, hard_gate=np.zeros(n, dtype=bool),
            extras={"isolation_score": score, "tail_quantile": quantile},
        )
        scores.add_reason(tail_depth > 0, "m6_joint_context_isolation_outlier")
        scores.add_reason(unseen, "m6_joint_unseen_action_class")
        return scores

    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        """Score a whole frame; `context["state_vec"]` is M3's causal state of the same rows."""
        return self.score_columns(self.columns_of(df), (context or {}).get("state_vec"))

    def score_row(self, row: Mapping[str, Any] | pd.Series, *, m3_state: np.ndarray | None = None) -> FrameScores:
        """Single request from a plain mapping plus the subject's current causal M3 state."""
        return self.score_columns(self.row_columns(row), None if m3_state is None else np.asarray(m3_state)[None, :])
