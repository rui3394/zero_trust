"""Feature encoding for M3 (train-only vocabulary) and per-subject causal window indexing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from zt_engine.schema import M3_CATEGORICAL_COLUMNS, M3_NUMERIC_COLUMNS, RoleTier

UNK = 0  # embedding index reserved for anything never observed during training
DEFAULT_MAX_ASSET_CLUSTERS = 48
ROLE_INDEX = {tier.value: i + 1 for i, tier in enumerate(RoleTier)}
# Frame columns read by `encode_m3`: the categorical source columns, the numeric sources
# (`hour_sin/cos` derive from `hour_of_day`, `asset_cluster` from `asset_id`) and the window keys.
M3_RAW_INPUT_COLUMNS: tuple[str, ...] = (
    "subject_role_tier",
    "subject_domain",
    "action_canonical",
    "asset_sensitivity",
    "host_class",
    "asset_id",
    "hour_of_day",
    "is_off_hours",
    "is_weekend",
    "exfil_channel_flag",
    "cross_domain_flag",
    "log_time_gap",
    "recent_cross_host_count",
    "subject_id",
    "timestamp",
    "host_id",
)
NLL_REF_PERCENTILE = 99.0
DEV_REF_PERCENTILE = 95.0


@dataclass
class FeatureSpec:
    """Vocabularies and normalization references fitted on the train split only."""

    domain_index: dict[str, int] = field(default_factory=dict)
    asset_cluster_index: dict[str, int] = field(default_factory=dict)
    action_index: dict[str, int] = field(default_factory=dict)
    ref_nll: float = 1.0
    ref_dev: dict[str, float] = field(default_factory=dict)

    @property
    def n_domains(self) -> int:
        return len(self.domain_index) + 1

    @property
    def n_assets(self) -> int:
        return len(self.asset_cluster_index) + 1

    @property
    def n_actions(self) -> int:
        return len(self.action_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_index": dict(self.domain_index),
            "asset_cluster_index": dict(self.asset_cluster_index),
            "action_index": dict(self.action_index),
            "ref_nll": self.ref_nll,
            "ref_dev": dict(self.ref_dev),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureSpec:
        return cls(
            domain_index={str(k): int(v) for k, v in payload["domain_index"].items()},
            asset_cluster_index=dict(payload["asset_cluster_index"]),
            action_index=dict(payload["action_index"]),
            ref_nll=float(payload["ref_nll"]),
            ref_dev=dict(payload["ref_dev"]),
        )


def fit_feature_spec(
    train_df: pd.DataFrame, *, max_asset_clusters: int = DEFAULT_MAX_ASSET_CLUSTERS
) -> FeatureSpec:
    """Index only the domains / asset clusters / actions observed in the train split."""
    domain_labels = sorted(set(train_df["subject_domain"].astype(str)))
    actions = sorted(set(train_df["action_canonical"].astype(str)))
    assets = train_df["asset_id"].astype(str).value_counts().head(max_asset_clusters).index.tolist()
    spec = FeatureSpec(
        domain_index={label: i + 1 for i, label in enumerate(domain_labels)},
        asset_cluster_index={asset: i + 1 for i, asset in enumerate(sorted(assets))},
        action_index={action: i for i, action in enumerate(actions)},
    )
    return spec


def encode_m3(df: pd.DataFrame, spec: FeatureSpec) -> dict[str, np.ndarray]:
    """Whitelisted M3 tensors: categorical indices (0 = unknown) and numeric context."""
    n = len(df)
    role = df["subject_role_tier"].astype(str).map(ROLE_INDEX).fillna(UNK).to_numpy(dtype=np.int64)
    domain = (
        df["subject_domain"].astype(str).map(spec.domain_index).fillna(UNK).to_numpy(dtype=np.int64)
    )
    sens = np.clip(df["asset_sensitivity"].fillna(0).to_numpy(dtype=np.int64), 0, 3).astype(np.int64)
    host_class = np.clip(df["host_class"].fillna(0).to_numpy(dtype=np.int64), 0, 4).astype(np.int64)
    asset = df["asset_id"].astype(str).map(spec.asset_cluster_index).fillna(UNK).to_numpy(dtype=np.int64)
    action = df["action_canonical"].astype(str)
    action_idx = action.map(spec.action_index).to_numpy(dtype=np.float64)
    unseen_action = np.isnan(action_idx)
    target = np.nan_to_num(action_idx, nan=-1.0).astype(np.int64)  # -1 = no train baseline
    cat = np.stack(
        [
            role,
            domain,
            target + 1,  # 0 = unseen action class
            sens,
            host_class + 1,  # 0 = unknown owner
            asset,
        ],
        axis=1,
    )
    hour = df["hour_of_day"].to_numpy(dtype=np.float64)
    num = np.stack(
        [
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
            df["is_off_hours"].to_numpy(dtype=np.float64),
            df["is_weekend"].to_numpy(dtype=np.float64),
            df["exfil_channel_flag"].to_numpy(dtype=np.float64),
            df["cross_domain_flag"].to_numpy(dtype=np.float64),
            df["log_time_gap"].to_numpy(dtype=np.float64),
            np.log1p(df["recent_cross_host_count"].to_numpy(dtype=np.float64)) / 3.0,
        ],
        axis=1,
    ).astype(np.float32)
    same_host = pd.factorize(df["host_id"].astype(str))[0].astype(np.int64)
    same_asset = pd.factorize(df["asset_id"].astype(str))[0].astype(np.int64)
    return {
        "cat": cat,
        "num": num,
        "target": target,
        "unseen_action": unseen_action,
        "same_host": same_host,
        "same_asset": same_asset,
        "n": n,
    }


@dataclass
class EventWindows:
    """Consecutive, non-overlapping windows of `window_size` events per subject (chronological)."""

    order: np.ndarray  # event row index -> position in the chronological per-subject stream
    offsets: np.ndarray  # (n_windows + 1,) boundaries into `order`
    subject_keys: np.ndarray  # (n_windows,) subject label per window

    @property
    def n_windows(self) -> int:
        return len(self.offsets) - 1

    def window_of_event(self) -> np.ndarray:
        """Event row index -> window id."""
        out = np.empty(len(self.order), dtype=np.int64)
        repeats = np.diff(self.offsets)
        out[self.order] = np.repeat(np.arange(self.n_windows), repeats)
        return out

    def position_of_event(self) -> np.ndarray:
        out = np.empty(len(self.order), dtype=np.int64)
        out[self.order] = np.arange(len(self.order)) - np.repeat(self.offsets[:-1], np.diff(self.offsets))
        return out


def build_windows(df: pd.DataFrame, *, window_size: int = 50) -> EventWindows:
    """Index per-subject chronological windows without ever mixing two subjects."""
    ts = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    user = df["subject_id"].astype(str).to_numpy()
    order = np.lexsort((ts, user))
    sorted_user = user[order]
    change = np.flatnonzero(np.r_[True, sorted_user[1:] != sorted_user[:-1]])
    within = np.arange(len(order)) - np.repeat(change, np.diff(np.r_[change, len(order)]))
    if window_size <= 0:
        raise ValueError("window_size must be a positive integer")
    starts = np.flatnonzero(within % window_size == 0)
    offsets = np.r_[starts, len(order)].astype(np.int64)
    return EventWindows(order=order, offsets=offsets, subject_keys=sorted_user[starts])


class WindowedHistory:
    """Serving-side view of the batch windows: the earlier events of an event's own M3 window.

    A single request is scored against exactly the history the batch evaluation used, so the
    decision taken online is identical to the one measured offline (same window, same position,
    same confidence). The history only ever contains events *before* the request.
    """

    def __init__(self, df: pd.DataFrame, *, window_size: int = 50) -> None:
        self.frame = df
        self.window_size = window_size
        windows = build_windows(df, window_size=window_size)
        position = windows.position_of_event()  # 0-based index of the event inside its window
        self._position = position
        # Index of each event inside the chronological `order` array (window start + position).
        self._order_index = windows.offsets[windows.window_of_event()] + position
        self._labels = df.index.to_numpy()[windows.order]

    def past_labels(self, label) -> np.ndarray:
        """Row labels of the earlier events in the window that ends at the row labelled `label`."""
        row = int(self.frame.index.get_loc(label))
        end = int(self._order_index[row])
        return self._labels[end - int(self._position[row]) : end]

    def history(self, label) -> pd.DataFrame:
        labels = self.past_labels(label)
        return self.frame.loc[labels] if len(labels) else pd.DataFrame()
