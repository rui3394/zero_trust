"""Dual-speed graph engine: macro heterogeneous graph cache (G_t) and causal sub-session graphs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EXPLICIT_HOST_BONUS = 0.5
EXPLICIT_ASSET_BONUS = 0.5


class MacroHeterogeneousGraphCache:
    """Minute-level cache maintaining User-Host-Asset-Context relations for G_t.

    Structural edges (user -> hosts, user -> supervisor, user -> assets) come from the event
    stream; host ownership comes from the train-only `dedicated_owner_pc` table; asset
    sensitivity is a dynamic `C_t` state whose version bumps on every external label change.
    """

    def __init__(self) -> None:
        self.user_hosts: dict[str, set[str]] = {}
        self.asset_sensitivity: dict[str, int] = {}
        self.user_assets: dict[str, dict[str, int]] = {}
        self.supervisor_of: dict[str, str] = {}
        self.host_owner: dict[str, str] = {}
        self.asset_version: dict[str, int] = {}
        self.event_count: int = 0

    def update_from_events(self, events_df: Any) -> None:
        """Update structural edges and dynamic asset sensitivity states."""
        for row in pd.DataFrame(events_df)[
            ["subject_id", "host_id", "asset_id", "asset_sensitivity", "subject_supervisor_id"]
        ].itertuples(index=False):
            user, host, asset = str(row.subject_id), str(row.host_id), str(row.asset_id)
            self.user_hosts.setdefault(user, set()).add(host)
            counts = self.user_assets.setdefault(user, {})
            counts[asset] = counts.get(asset, 0) + 1
            sup = str(row.subject_supervisor_id)
            if sup and sup != "nan":
                self.supervisor_of[user] = sup
            self.set_asset_sensitivity(asset, int(row.asset_sensitivity))
            self.event_count += 1

    def set_host_owners(self, owner_pc_map: dict[str, str]) -> None:
        """Install the train-only `dedicated_owner_pc` table (never fitted on val/test)."""
        self.host_owner = dict(owner_pc_map)

    def set_asset_sensitivity(self, asset_id: str, level: int) -> int:
        """Set `c1..c3` for an asset; bumps its version only on a real change."""
        asset_id = str(asset_id)
        if self.asset_sensitivity.get(asset_id) != int(level):
            self.asset_sensitivity[asset_id] = int(level)
            self.asset_version[asset_id] = self.asset_version.get(asset_id, 0) + 1
        return self.asset_version[asset_id]

    def is_own_host(self, user: str, host: str) -> bool:
        return self.host_owner.get(str(host)) == str(user)

    def is_sup_host(self, user: str, host: str) -> bool:
        sup = self.supervisor_of.get(str(user))
        return bool(sup) and self.host_owner.get(str(host)) == sup

    def one_hop_profile(self, user: str) -> dict[str, float]:
        """Normalized 1-hop context distribution of a user over its logical assets."""
        counts = self.user_assets.get(str(user), {})
        total = sum(counts.values())
        return {asset: n / total for asset, n in counts.items()} if total else {}

    def one_hop_similarity(self, user: str, asset_id: str) -> float:
        """Cosine similarity between a user's 1-hop asset profile and a one-hot asset context."""
        profile = self.one_hop_profile(user)
        return float(profile.get(str(asset_id), 0.0) / (np.sqrt(sum(v * v for v in profile.values())) + 1e-12))

    def snapshot(self) -> dict[str, Any]:
        return {
            "users": len(self.user_hosts),
            "user_host_edges": sum(len(v) for v in self.user_hosts.values()),
            "supervisor_edges": len(self.supervisor_of),
            "owned_hosts": len(self.host_owner),
            "assets": len(self.asset_sensitivity),
            "events": self.event_count,
        }


def explicit_causal_adjacency(host_codes: Any, asset_codes: Any, valid: Any) -> Any:
    """Explicit graph for a batch of windows: strictly lower-triangular (`j <= i`), row-normalized.

    `host_codes` / `asset_codes` are `(B, n)` integer tensors (`-1` = unknown); equal codes add an
    edge bonus for past steps `j < i` (same host / same asset). Anything at `j > i` is exactly 0,
    and padded key positions are exactly 0, so no gradient or activation flows from the future.
    """
    import torch

    n = host_codes.shape[1]
    index = torch.arange(n, device=host_codes.device)
    lower_or_diag = (index[None, :] <= index[:, None]).to(host_codes.dtype)
    strictly_lower = (index[None, :] < index[:, None]).to(host_codes.dtype)
    same_host = ((host_codes[:, :, None] == host_codes[:, None, :]) & (host_codes[:, :, None] >= 0)).to(host_codes.dtype)
    same_asset = ((asset_codes[:, :, None] == asset_codes[:, None, :]) & (asset_codes[:, :, None] >= 0)).to(asset_codes.dtype)
    adj = lower_or_diag + EXPLICIT_HOST_BONUS * same_host * strictly_lower + EXPLICIT_ASSET_BONUS * same_asset * strictly_lower
    adj = adj * valid[:, None, :].to(adj.dtype)
    return adj / adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def build_causal_subsession_window(
    events_sequence: np.ndarray,
    *,
    window_size: int = 50,
    host_codes: np.ndarray | None = None,
    asset_codes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal explicit adjacency (lower-triangular j <= i) and feature tensor for window n<=50.

    `events_sequence` is `(n, d)`; only the most recent `window_size` rows are kept. The returned
    adjacency is `(n, n)` with an exactly-zero strict upper triangle.
    """
    import torch

    feats = np.asarray(events_sequence, dtype=np.float32)[-window_size:]
    n = len(feats)
    host = np.full(n, -1, dtype=np.int64) if host_codes is None else np.asarray(host_codes[-n:], dtype=np.int64)
    asset = np.full(n, -1, dtype=np.int64) if asset_codes is None else np.asarray(asset_codes[-n:], dtype=np.int64)
    adj = explicit_causal_adjacency(
        torch.from_numpy(host)[None], torch.from_numpy(asset)[None], torch.ones(1, n)
    )[0].numpy()
    return adj, feats


def causal_mask(n: int) -> np.ndarray:
    """Boolean `(n, n)` mask of allowed `j <= i` connections."""
    index = np.arange(n)
    return index[None, :] <= index[:, None]
