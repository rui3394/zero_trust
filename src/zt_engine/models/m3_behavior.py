"""M3: causal DualGCN + unidirectional GRU behavior model with multi-head event prediction.

Causality contract
------------------
Every quantity at step ``i`` is a function of steps ``<= i`` only:
* the explicit graph links ``i`` to the previous ``explicit_window`` events (strictly lower
  triangular plus the self loop);
* the implicit graph is a learned attention over the previous ``implicit_window`` events with a
  Gumbel-Softmax estimator during training (plain Softmax when scoring);
* the recurrence is a unidirectional GRU whose state is never reset at a fixed block boundary.
``causal_only=False`` is the ablation control group (full attention + bidirectional recurrence).

An event is scored by how poorly its own ``action_canonical / host_class / asset_sensitivity /
exfil_channel_flag / is_off_hours`` are predicted from the state *before* it. The four context
heads are defined on fields every deployment shares, so the score stays meaningful on a target
dataset whose action vocabulary was never seen during training.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from zt_engine.models.base import BaseTrustModel, FrameScores
from zt_engine.models.features import ROLE_INDEX, FeatureSpec, encode_m3, fit_feature_spec
from zt_engine.schema import M3_FEATURE_COLUMNS, M3_NUMERIC_COLUMNS, find_leaking_columns

# Anti-leakage guard: validated at import time so a renamed column can never smuggle `eval_*`,
# cheat words, metadata tokens or the device/Wazuh alert channel into M3.
assert find_leaking_columns(M3_FEATURE_COLUMNS) == [], find_leaking_columns(M3_FEATURE_COLUMNS)
assert "device_alert_level" not in M3_FEATURE_COLUMNS

EMBEDDING_SIZES = (4, 4, 8, 2, 3, 8)  # role, domain, action, sensitivity, host_class, asset_cluster
HEADS: tuple[str, ...] = ("action", "host_class", "asset_sensitivity", "exfil_channel", "off_hours")
HEAD_WEIGHTS = np.array([0.35, 0.20, 0.15, 0.15, 0.15])
DEVIATION_WEIGHT = 0.6
CONTRASTIVE_WEIGHT = 0.1
REF_PERCENTILE = 99.0
DEV_REF_PERCENTILE = 95.0
UNSEEN_ACTION_CONFIDENCE = 0.7  # the action head is skipped, so the confidence follows
DEFAULT_EXPLICIT_WINDOW = 50
DEFAULT_IMPLICIT_WINDOW = 200
BATCH_ROWS = 6_000  # CPU cap on B * L per batch (memory of gathered trailing windows)
BATCH_ROWS_CUDA = 32_000  # GPU T4 (15 GB VRAM) cap for ~3x faster full-scale batch scoring
CROP_LENGTH = 96
LOW_LIKELIHOOD_RATIO = 2.0
RISK_ROWS = 262_144  # rows per pass of the per-row risk laws: a `(rows, hidden_dim)` float64 block is 64 MB

# Empirical-Bayes shrinkage of an event's role-prototype deviation / head NLL toward the subject's
# own 5%-trimmed reference, in z-space (`z_space_shrink`). Fitted on the train partition only.
MAD_TO_STD = 1.4826  # median absolute deviation -> sigma under normality
SCALE_FLOOR = 1e-3
DEFAULT_SHRINKAGE: dict[str, Any] = {
    "enabled": True,
    "mode": "z_shrink",  # "role_only" (lam=0) | "naive_user" (lam=1, untrimmed/unfloored) | "z_shrink" (full)
    "kappa": 250.0,  # pseudo-count of the role reference against the user's own train samples
    "alpha_dev": 0.50,  # largest share of the user's own z in the effective deviation z
    "alpha_nll": 0.35,  # ... and in the effective head-NLL z
    "trim_q": 0.95,  # a user's own reference drops its most deviating top `1 - trim_q` samples
    "dev_std_floor": 0.55,  # a user's deviation scale is never below this share of the role's
    "nll_std_floor": 0.60,  # ... same for the head-NLL scale
    "min_user_events": 50,  # below this the user keeps the pure role reference (`lam = 0`)
}
SHRINKAGE_MODES: tuple[str, ...] = ("role_only", "naive_user", "z_shrink")
M3_BACKBONES: tuple[str, ...] = ("dual_gcn_gru", "plain_gru", "causal_transformer")
INDEX_ROLE = {v: k for k, v in ROLE_INDEX.items()}


def weighted_risk(nll: np.ndarray, unseen: np.ndarray, ref_nll: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(risk, ratio, weights)`: per-head NLL over its reference, averaged with `HEAD_WEIGHTS`.

    An unseen action class drops the action head and renormalises. One definition shared by the
    batch scorer and the single-request path, so both compute the same `risk` bit for bit: every
    operation is a per-row law over the heads, applied in passes of `RISK_ROWS` rows so that
    `weights * ratio` never exists for the whole stream at once.
    """
    ratio = np.asarray(nll, dtype=np.float64) / np.maximum(np.asarray(ref_nll, dtype=np.float64), 1e-6)
    unseen = np.asarray(unseen, dtype=bool)
    n = len(ratio)
    weights = np.empty((n, len(HEAD_WEIGHTS)), dtype=np.float64)
    risk = np.empty(n, dtype=np.float64)
    for start in range(0, n, RISK_ROWS):
        stop = min(start + RISK_ROWS, n)
        block = np.repeat(HEAD_WEIGHTS[None, :], stop - start, axis=0)
        block[unseen[start:stop], 0] = 0.0
        block = block / block.sum(axis=1, keepdims=True)
        weights[start:stop] = block
        risk[start:stop] = (block * ratio[start:stop]).sum(axis=1)
    return risk, ratio, weights


class RowLookup:
    """Gather a per-key table over a column: `[table.get(key, default) for key in keys]`, bit for
    bit, with one Python lookup per *distinct* key and one indexed gather.

    On the full stream (millions of rows, a handful of roles / a few thousand users) the row-by-row
    comprehension would build a multi-million-element Python list; several tables read over the
    same column share one factorization.
    """

    __slots__ = ("codes", "uniques", "n")

    def __init__(self, keys: np.ndarray) -> None:
        self.n = len(keys)
        self.codes, self.uniques = pd.factorize(keys)

    def __call__(self, table: Mapping[str, Any], default: Any, *, dtype: Any = np.float64) -> np.ndarray:
        values = np.array([table.get(key, default) for key in self.uniques], dtype=dtype)
        out = np.full(self.n, default, dtype=dtype)  # a missing key (NaN) has no entry and takes the default
        known = self.codes >= 0
        out[known] = values[self.codes[known]]
        return out


def z_space_shrink(
    value: np.ndarray,
    user_value: np.ndarray,
    weight: np.ndarray,
    loc_role: np.ndarray,
    scale_role: np.ndarray,
    loc_user: np.ndarray,
    scale_user: np.ndarray,
) -> np.ndarray:
    """Shrink one score between its role baseline and the subject's own, all expressed as z.

    `z = (1 - weight) * z_role + weight * z_user`, mapped back onto the role scale and floored at
    0. A row with `weight == 0` (unseen / unprofiled user, or a skipped head) returns `value`
    itself, which is exactly the unshrunk role reference.
    """
    value = np.asarray(value, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if not np.any(weight > 0.0):
        return value
    z_role = (value - loc_role) / scale_role
    z_user = (np.asarray(user_value, dtype=np.float64) - loc_user) / scale_user
    shrunk = loc_role + scale_role * ((1.0 - weight) * z_role + weight * z_user)
    return np.where(weight > 0.0, np.maximum(0.0, shrunk), value)


@dataclass
class M3TrainData:
    """Chronological frame plus the positions that may contribute to the loss."""

    df: pd.DataFrame
    loss_mask: np.ndarray


def resolve_device(device: str) -> torch.device:
    """`auto` resolves to CUDA when available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def band_mask(length: int, window: int, causal_only: bool = True, device: Any = None) -> torch.Tensor:
    """`(L, L)` bool mask of the allowed links: `j <= i` (or everything) and `i - j < window`."""
    index = torch.arange(length, device=device)
    lower = index[None, :] <= index[:, None]
    inside = index[None, :] > index[:, None] - window
    return (lower & inside) if causal_only else torch.ones(length, length, dtype=torch.bool, device=device)


class CausalDualGCNGRU(nn.Module):
    """Explicit + implicit (Gumbel-Softmax) 2-layer GCNs -> gate -> unidirectional GRU -> heads."""

    def __init__(
        self,
        n_domains: int,
        n_assets: int,
        n_actions: int,
        *,
        n_numeric: int = len(M3_NUMERIC_COLUMNS),
        hidden_dim: int = 32,
        gcn_dim: int = 16,
        causal_only: bool = True,
        explicit_window: int = DEFAULT_EXPLICIT_WINDOW,
        implicit_window: int = DEFAULT_IMPLICIT_WINDOW,
    ) -> None:
        super().__init__()
        self.causal_only = causal_only
        self.explicit_window = explicit_window
        self.implicit_window = implicit_window
        self.tau = 1.0
        sizes = (len(ROLE_INDEX) + 1, n_domains, n_actions + 1, 4, 6, n_assets)  # +1 = unknown index
        self.embeddings = nn.ModuleList([nn.Embedding(size, dim) for size, dim in zip(sizes, EMBEDDING_SIZES)])
        self.num_proj = nn.Linear(n_numeric, 8)
        self.in_proj = nn.Linear(sum(EMBEDDING_SIZES) + 8, hidden_dim)
        self.explicit_1 = nn.Linear(hidden_dim, gcn_dim)
        self.explicit_2 = nn.Linear(gcn_dim, gcn_dim)
        self.query = nn.Linear(hidden_dim, 16, bias=False)
        self.key = nn.Linear(hidden_dim, 16, bias=False)
        self.decay = nn.Parameter(torch.tensor(2.0))  # attention fade per step of distance
        self.implicit_1 = nn.Linear(hidden_dim, gcn_dim)
        self.implicit_2 = nn.Linear(gcn_dim, gcn_dim)
        self.fuse_gate = nn.Linear(2 * gcn_dim, gcn_dim)
        self.norm = nn.LayerNorm(gcn_dim)
        self.gru = nn.GRU(gcn_dim, hidden_dim, batch_first=True, bidirectional=not causal_only)
        self.bi_proj = nn.Linear(2 * hidden_dim, hidden_dim) if not causal_only else nn.Identity()
        self.init_state = nn.Parameter(torch.zeros(hidden_dim))
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.head_action = nn.Linear(hidden_dim, n_actions)
        self.head_host = nn.Linear(hidden_dim, 5)
        self.head_sensitivity = nn.Linear(hidden_dim, 3)
        self.head_binary = nn.Linear(hidden_dim, 2)  # exfil_channel_flag, is_off_hours
        self.prototypes = nn.Parameter(torch.randn(len(ROLE_INDEX) + 1, hidden_dim) * 0.1)

    def embed(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        parts = [emb(cat[..., i]) for i, emb in enumerate(self.embeddings)] + [self.num_proj(num)]
        return torch.tanh(self.in_proj(torch.cat(parts, dim=-1)))

    def node_features(
        self, x: torch.Tensor, same_host: torch.Tensor, same_asset: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Graph-aggregated node states; row ``i`` only reads its own trailing band of rows ``<= i``.

        Banded form of the dense lower-triangular adjacency: row ``i`` attends to at most the
        previous ``window`` rows, so the cost is O(L * window) instead of O(L^2) and the online
        path runs this very same function on the short trailing sequence.
        """
        if not self.causal_only:  # ablation control group: every row sees the whole block
            return self._node_features_dense(x, same_host, same_asset, valid)
        batch, length, _ = x.shape

        def trailing(values: torch.Tensor, width: int) -> torch.Tensor:
            """`(B, L, k) -> (B, L, width, k)`: for step `i` the rows `i, i-1, ..., i-width+1`.

            A left padding of `width - 1` zero rows turns the trailing window into `unfold`, a
            zero-copy view, so the aggregation is one small matrix product per layer.
            """
            padded = F.pad(values, (0, 0, width - 1, 0))
            return padded.unfold(1, width, 1).permute(0, 1, 3, 2)

        def is_past(width: int) -> torch.Tensor:
            """`(1, 1, width)`: window slots that are *earlier* rows (the newest slot is the row itself)."""
            return (torch.arange(width, device=x.device) < width - 1)[None, None, :]

        def reachable(width: int) -> torch.Tensor:
            """`(B, L, width)`: window slots that hold a real row (padding is never reachable)."""
            padded = F.pad(valid, (width - 1, 0)).unfold(1, width, 1) > 0.5
            return padded & (valid[:, :, None] > 0.5)

        # ---- explicit graph: fixed weights over the trailing `explicit_window` rows
        near = self.explicit_window
        earlier = is_past(near)
        same_h = (trailing(same_host[..., None], near)[..., 0] == same_host[:, :, None]) & (same_host[:, :, None] >= 0) & earlier
        same_a = (trailing(same_asset[..., None], near)[..., 0] == same_asset[:, :, None]) & (same_asset[:, :, None] >= 0) & earlier
        weight = 1.0 + 0.5 * same_h.to(x.dtype) + 0.5 * same_a.to(x.dtype)
        weight = weight * reachable(near).to(x.dtype)
        weight = weight / weight.sum(dim=2, keepdim=True).clamp_min(1e-6)
        explicit = F.relu(torch.einsum("blw,blwg->blg", weight, trailing(self.explicit_1(x), near)))
        explicit = F.relu(torch.einsum("blw,blwg->blg", weight, trailing(self.explicit_2(explicit), near)))

        # ---- implicit graph: learned attention over the trailing `implicit_window` rows
        far = self.implicit_window
        logits = torch.einsum("ble,blce->blc", self.query(x), trailing(self.key(x), far)) / (self.key.out_features ** 0.5)
        # slots are ordered oldest -> newest, so the distance of slot `w` is `far - 1 - w`
        logits = logits - F.softplus(self.decay) * (far - 1 - torch.arange(far, device=x.device))[None, None, :].to(x.dtype)
        reach = reachable(far)
        logits = logits.masked_fill(~reach, -1e9)
        attention = F.gumbel_softmax(logits, tau=self.tau, dim=-1) if self.training else torch.softmax(logits, dim=-1)
        attention = attention * reach.to(x.dtype)
        implicit = F.relu(torch.einsum("blc,blcg->blg", attention, trailing(self.implicit_1(x), far)))
        implicit = F.relu(torch.einsum("blc,blcg->blg", attention, trailing(self.implicit_2(implicit), far)))

        gate = torch.sigmoid(self.fuse_gate(torch.cat([explicit, implicit], dim=-1)))
        return self.norm(gate * explicit + (1.0 - gate) * implicit)

    def _node_features_dense(
        self, x: torch.Tensor, same_host: torch.Tensor, same_asset: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        length = x.shape[1]
        allowed = band_mask(length, self.explicit_window, self.causal_only, x.device)
        strictly_lower = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=-1)
        same_host_edge = (same_host[:, :, None] == same_host[:, None, :]) & (same_host[:, :, None] >= 0)
        same_asset_edge = (same_asset[:, :, None] == same_asset[:, None, :]) & (same_asset[:, :, None] >= 0)
        adj = (
            allowed[None].to(x.dtype) + 0.5 * (same_host_edge & strictly_lower[None]).to(x.dtype)
            + 0.5 * (same_asset_edge & strictly_lower[None]).to(x.dtype)
        )
        adj = adj * valid[:, None, :].to(x.dtype)
        adj = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        explicit = F.relu(torch.bmm(adj, self.explicit_1(x)))
        explicit = F.relu(torch.bmm(adj, self.explicit_2(explicit)))
        logits = torch.bmm(self.query(x), self.key(x).transpose(1, 2)) / (self.query.out_features ** 0.5)
        if self.causal_only:
            steps = torch.arange(length, device=x.device)
            distance = (steps[:, None] - steps[None, :]).clamp_min(0).to(x.dtype)
            logits = logits - F.softplus(self.decay) * distance[None]
        reach = band_mask(length, self.implicit_window, self.causal_only, x.device)
        logits = logits.masked_fill(~reach[None], -1e9).masked_fill(valid[:, None, :] == 0, -1e9)
        implicit_adj = F.gumbel_softmax(logits, tau=self.tau, dim=-1) if self.training else torch.softmax(logits, dim=-1)
        implicit = F.relu(torch.bmm(implicit_adj, self.implicit_1(x)))
        implicit = F.relu(torch.bmm(implicit_adj, self.implicit_2(implicit)))
        gate = torch.sigmoid(self.fuse_gate(torch.cat([explicit, implicit], dim=-1)))
        return self.norm(gate * explicit + (1.0 - gate) * implicit)

    def decode(self, states: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "action": self.head_action(states),
            "host_class": self.head_host(states),
            "asset_sensitivity": self.head_sensitivity(states),
            "binary": self.head_binary(states),
        }

    def initial_logits(self, batch: int) -> dict[str, torch.Tensor]:
        """Prediction for the very first step of a subject, made from the learnable initial state."""
        state = torch.tanh(self.init_proj(self.init_state))
        return {name: head[None, None, :].expand(batch, 1, head.shape[-1]) for name, head in self.decode(state).items()}

    def forward(
        self, cat: torch.Tensor, num: torch.Tensor, same_host: torch.Tensor, same_asset: torch.Tensor, valid: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Per-step predictions of step ``i`` made from the state at ``i - 1`` (never at ``i``)."""
        x = self.embed(cat, num)
        states = self.bi_proj(self.gru(self.node_features(x, same_host, same_asset, valid))[0])
        logits = self.decode(states)
        first = self.initial_logits(x.shape[0])
        return {name: torch.cat([first[name], head[:, :-1]], dim=1) for name, head in logits.items()}, F.normalize(states, dim=-1)

    def gru_step(self, hidden: torch.Tensor, node: torch.Tensor) -> torch.Tensor:
        """One recurrent step for the online path (same cell and weights as the batch path)."""
        return self.gru(node[None, None], hidden[None])[1][0]


class PlainGRUNet(nn.Module):
    """Strictly causal unidirectional GRU sequence backbone (no GCN layers)."""

    backbone_name: str = "plain_gru"

    def __init__(
        self,
        n_domains: int,
        n_assets: int,
        n_actions: int,
        *,
        n_numeric: int = len(M3_NUMERIC_COLUMNS),
        hidden_dim: int = 32,
        causal_only: bool = True,
        explicit_window: int = DEFAULT_EXPLICIT_WINDOW,
        implicit_window: int = DEFAULT_IMPLICIT_WINDOW,
    ) -> None:
        super().__init__()
        self.causal_only = causal_only
        self.explicit_window = explicit_window
        self.implicit_window = implicit_window
        self.tau = 1.0
        sizes = (len(ROLE_INDEX) + 1, n_domains, n_actions + 1, 4, 6, n_assets)
        self.embeddings = nn.ModuleList([nn.Embedding(size, dim) for size, dim in zip(sizes, EMBEDDING_SIZES)])
        self.num_proj = nn.Linear(n_numeric, 8)
        self.in_proj = nn.Linear(sum(EMBEDDING_SIZES) + 8, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=not causal_only)
        self.bi_proj = nn.Linear(2 * hidden_dim, hidden_dim) if not causal_only else nn.Identity()
        self.init_state = nn.Parameter(torch.zeros(hidden_dim))
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.head_action = nn.Linear(hidden_dim, n_actions)
        self.head_host = nn.Linear(hidden_dim, 5)
        self.head_sensitivity = nn.Linear(hidden_dim, 3)
        self.head_binary = nn.Linear(hidden_dim, 2)
        self.prototypes = nn.Parameter(torch.randn(len(ROLE_INDEX) + 1, hidden_dim) * 0.1)

    def embed(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        parts = [emb(cat[..., i]) for i, emb in enumerate(self.embeddings)] + [self.num_proj(num)]
        return torch.tanh(self.in_proj(torch.cat(parts, dim=-1)))

    def decode(self, states: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "action": self.head_action(states),
            "host_class": self.head_host(states),
            "asset_sensitivity": self.head_sensitivity(states),
            "binary": self.head_binary(states),
        }

    def initial_logits(self, batch: int) -> dict[str, torch.Tensor]:
        state = torch.tanh(self.init_proj(self.init_state))
        return {name: head[None, None, :].expand(batch, 1, head.shape[-1]) for name, head in self.decode(state).items()}

    def forward(
        self, cat: torch.Tensor, num: torch.Tensor, same_host: torch.Tensor, same_asset: torch.Tensor, valid: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        del same_host, same_asset, valid
        x = self.embed(cat, num)
        states = self.bi_proj(self.gru(x)[0])
        logits = self.decode(states)
        first = self.initial_logits(x.shape[0])
        return {name: torch.cat([first[name], head[:, :-1]], dim=1) for name, head in logits.items()}, F.normalize(states, dim=-1)

    def gru_step(self, hidden: torch.Tensor, node: torch.Tensor) -> torch.Tensor:
        return self.gru(node[None, None], hidden[None])[1][0]


class _CausalWindowAttnBlock(nn.Module):
    """Pre-LN band-causal multi-head self-attention block with relative distance bias (O(L * W) memory)."""

    def __init__(self, hidden_dim: int, n_heads: int, window: int, *, causal_only: bool = True) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.window = int(window)
        self.causal_only = bool(causal_only)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, self.window))
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, length, d = x.shape
        h_in = self.norm1(x)
        q = self.q_proj(h_in).view(b, length, self.n_heads, self.head_dim)
        k = self.k_proj(h_in)
        v = self.v_proj(h_in)
        scale = self.head_dim ** -0.5
        if self.causal_only:
            w = self.window
            k_win = F.pad(k, (0, 0, w - 1, 0)).unfold(1, w, 1).permute(0, 1, 3, 2).view(b, length, w, self.n_heads, self.head_dim)
            v_win = F.pad(v, (0, 0, w - 1, 0)).unfold(1, w, 1).permute(0, 1, 3, 2).view(b, length, w, self.n_heads, self.head_dim)
            reach = (F.pad(valid, (w - 1, 0)).unfold(1, w, 1) > 0.5) & (valid[:, :, None] > 0.5)
            scores = torch.einsum("blhd,blwhd->blhw", q, k_win) * scale + self.rel_bias[None, None, :, :]
            scores = scores.masked_fill(~reach[:, :, None, :], -1e9)
            attn = torch.softmax(scores, dim=-1) * reach[:, :, None, :].to(x.dtype)
            ctx = torch.einsum("blhw,blwhd->blhd", attn, v_win).reshape(b, length, d)
        else:
            k_full = k.view(b, length, self.n_heads, self.head_dim)
            v_full = v.view(b, length, self.n_heads, self.head_dim)
            reach = (valid[:, None, :] > 0.5) & (valid[:, :, None] > 0.5)
            scores = torch.einsum("blhd,bshd->blhs", q, k_full) * scale
            scores = scores.masked_fill(~reach[:, :, None, :], -1e9)
            attn = torch.softmax(scores, dim=-1) * reach[:, :, None, :].to(x.dtype)
            ctx = torch.einsum("blhs,bshd->blhd", attn, v_full).reshape(b, length, d)
        x = x + self.o_proj(ctx)
        x = x + self.ffn(self.norm2(x))
        return x

    def step(self, x_t: torch.Tensor, k_ring: Any, v_ring: Any) -> torch.Tensor:
        """Exact O(W) single-step causal attention matching `forward` bit-for-bit."""
        h_in = self.norm1(x_t)
        q_t = self.q_proj(h_in).view(self.n_heads, self.head_dim)
        k_t = self.k_proj(h_in)
        v_t = self.v_proj(h_in)
        k_win = k_ring.append_and_view(k_t)
        v_win = v_ring.append_and_view(v_t)
        p = k_win.shape[0]
        k_view = k_win.view(p, self.n_heads, self.head_dim)
        v_view = v_win.view(p, self.n_heads, self.head_dim)
        scores = torch.einsum("hd,phd->hp", q_t, k_view) * (self.head_dim ** -0.5) + self.rel_bias[:, self.window - p :]
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("hp,phd->hd", attn, v_view).reshape(self.hidden_dim)
        out = x_t + self.o_proj(ctx)
        return out + self.ffn(self.norm2(out))


class CausalTransformerNet(nn.Module):
    """Strictly causal 2-layer band-window Transformer sequence backbone."""

    backbone_name: str = "causal_transformer"

    def __init__(
        self,
        n_domains: int,
        n_assets: int,
        n_actions: int,
        *,
        n_numeric: int = len(M3_NUMERIC_COLUMNS),
        hidden_dim: int = 32,
        causal_only: bool = True,
        explicit_window: int = DEFAULT_EXPLICIT_WINDOW,
        implicit_window: int = DEFAULT_IMPLICIT_WINDOW,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.causal_only = causal_only
        self.explicit_window = explicit_window
        self.implicit_window = implicit_window
        self.tau = 1.0
        n_heads = 4 if hidden_dim % 4 == 0 else (2 if hidden_dim % 2 == 0 else 1)
        sizes = (len(ROLE_INDEX) + 1, n_domains, n_actions + 1, 4, 6, n_assets)
        self.embeddings = nn.ModuleList([nn.Embedding(size, dim) for size, dim in zip(sizes, EMBEDDING_SIZES)])
        self.num_proj = nn.Linear(n_numeric, 8)
        self.in_proj = nn.Linear(sum(EMBEDDING_SIZES) + 8, hidden_dim)
        self.blocks = nn.ModuleList(
            [_CausalWindowAttnBlock(hidden_dim, n_heads, explicit_window, causal_only=causal_only) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.init_state = nn.Parameter(torch.zeros(hidden_dim))
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.head_action = nn.Linear(hidden_dim, n_actions)
        self.head_host = nn.Linear(hidden_dim, 5)
        self.head_sensitivity = nn.Linear(hidden_dim, 3)
        self.head_binary = nn.Linear(hidden_dim, 2)
        self.prototypes = nn.Parameter(torch.randn(len(ROLE_INDEX) + 1, hidden_dim) * 0.1)

    def embed(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        parts = [emb(cat[..., i]) for i, emb in enumerate(self.embeddings)] + [self.num_proj(num)]
        return torch.tanh(self.in_proj(torch.cat(parts, dim=-1)))

    def decode(self, states: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "action": self.head_action(states),
            "host_class": self.head_host(states),
            "asset_sensitivity": self.head_sensitivity(states),
            "binary": self.head_binary(states),
        }

    def initial_logits(self, batch: int) -> dict[str, torch.Tensor]:
        state = torch.tanh(self.init_proj(self.init_state))
        return {name: head[None, None, :].expand(batch, 1, head.shape[-1]) for name, head in self.decode(state).items()}

    def forward(
        self, cat: torch.Tensor, num: torch.Tensor, same_host: torch.Tensor, same_asset: torch.Tensor, valid: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        del same_host, same_asset
        h = self.embed(cat, num)
        for block in self.blocks:
            h = block(h, valid)
        states = self.final_norm(h)
        logits = self.decode(states)
        first = self.initial_logits(h.shape[0])
        return {name: torch.cat([first[name], head[:, :-1]], dim=1) for name, head in logits.items()}, F.normalize(states, dim=-1)


def build_m3_backbone(
    backbone: str,
    n_domains: int,
    n_assets: int,
    n_actions: int,
    *,
    hidden_dim: int = 32,
    causal_only: bool = True,
    explicit_window: int = DEFAULT_EXPLICIT_WINDOW,
    implicit_window: int = DEFAULT_IMPLICIT_WINDOW,
) -> nn.Module:
    if backbone == "dual_gcn_gru":
        return CausalDualGCNGRU(
            n_domains, n_assets, n_actions, hidden_dim=hidden_dim,
            causal_only=causal_only, explicit_window=explicit_window, implicit_window=implicit_window,
        )
    if backbone == "plain_gru":
        return PlainGRUNet(
            n_domains, n_assets, n_actions, hidden_dim=hidden_dim,
            causal_only=causal_only, explicit_window=explicit_window, implicit_window=implicit_window,
        )
    if backbone == "causal_transformer":
        return CausalTransformerNet(
            n_domains, n_assets, n_actions, hidden_dim=hidden_dim,
            causal_only=causal_only, explicit_window=explicit_window, implicit_window=implicit_window,
        )
    raise ValueError(f"Unsupported M3 backbone {backbone!r}; expected one of {M3_BACKBONES}")


def head_nll(out: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Per-step negative log-likelihood of every head, shaped like the batch `(B, L)`."""
    shape = target["action"].shape
    binary = F.binary_cross_entropy_with_logits(out["binary"], target["binary"], reduction="none")
    return {
        "action": F.cross_entropy(out["action"].flatten(0, 1), target["action"].flatten(), ignore_index=-1, reduction="none").view(shape),
        "host_class": F.cross_entropy(out["host_class"].flatten(0, 1), target["host_class"].flatten(), reduction="none").view(shape),
        "asset_sensitivity": F.cross_entropy(out["asset_sensitivity"].flatten(0, 1), target["asset_sensitivity"].flatten(), reduction="none").view(shape),
        "exfil_channel": binary[..., 0],
        "off_hours": binary[..., 1],
    }


class OnlineBehaviorState:
    """Per-subject incremental state for the single-request path (no pandas, no window rebuild).

    Holds the embedded rows of the trailing ``implicit_window`` events (for the two graphs) and
    the GRU hidden state, so a request costs one embedding lookup, one small graph aggregation
    and one recurrent step.
    """

    __slots__ = ("rows", "hidden", "depth")

    def __init__(self, window: int, hidden: torch.Tensor) -> None:
        self.rows: deque[tuple[torch.Tensor, int, int]] = deque(maxlen=window)
        self.hidden = hidden
        self.depth = 0


class BehaviorTrustModel(BaseTrustModel):
    """Causal multi-head behavior evaluator with a role-prototype normal-baseline deviation.

    Anti-leakage guarantees:
        - `causal_only=True`: strictly unidirectional recurrence and band-causal masks.
        - `allow_cheat_words=False` (the only supported value): cheat words never exist in the
          canonical Parquet, so they cannot be reintroduced here.
        - Never ingests `eval_*`, `atacante`, `_simulation`, `Description`, `content`, or `Level`.
    """

    model_name: str = "m3_behavior"

    def __init__(
        self,
        *,
        causal_only: bool = True,
        allow_cheat_words: bool = False,
        window_size: int = DEFAULT_EXPLICIT_WINDOW,
        hidden_dim: int = 32,
        device: str = "auto",
        implicit_window: int = DEFAULT_IMPLICIT_WINDOW,
        bayesian_shrinkage: Mapping[str, Any] | None = None,
        backbone: str = "dual_gcn_gru",
    ) -> None:
        if allow_cheat_words:
            raise ValueError(
                "allow_cheat_words=True is not supported: the canonical Parquet never stores "
                "Wikileaks/Dropbox/keylogger/Jobs tokens, so there is nothing to switch on."
            )
        if backbone not in M3_BACKBONES:
            raise ValueError(f"Unsupported M3 backbone {backbone!r}; expected one of {M3_BACKBONES}")
        self.causal_only = causal_only
        self.allow_cheat_words = allow_cheat_words
        self.window_size = window_size
        self.implicit_window = implicit_window
        self.hidden_dim = hidden_dim
        self.backbone = str(backbone)
        self.device_name = device
        self.device = resolve_device(device)
        raw_shrink = dict(bayesian_shrinkage or {})
        if "mode" in raw_shrink and raw_shrink["mode"] is not None:
            shrink_mode = str(raw_shrink["mode"])
            if shrink_mode not in SHRINKAGE_MODES:
                raise ValueError(f"Unsupported shrinkage mode {shrink_mode!r}; expected one of {SHRINKAGE_MODES}")
            shrink_enabled = shrink_mode != "role_only"
        else:
            shrink_enabled = bool(raw_shrink.get("enabled", DEFAULT_SHRINKAGE["enabled"]))
            shrink_mode = "z_shrink" if shrink_enabled else "role_only"
        self.shrinkage: dict[str, Any] = {
            **DEFAULT_SHRINKAGE,
            **{k: float(v) for k, v in raw_shrink.items() if k not in ("enabled", "mode")},
            "enabled": shrink_enabled,
            "mode": shrink_mode,
        }
        self.spec: FeatureSpec | None = None
        self.net: nn.Module | None = None
        self.ref_nll: np.ndarray | None = None  # per head: 99th percentile of normal train events
        self.ref_dev: dict[str, float] = {}
        self.shrink: dict[str, Any] | None = None  # role-level robust references (None = no shrinkage)
        self.user_count: dict[str, int] = {}  # usable train events per profiled user
        self._user_index: dict[str, int] = {}
        self._user_proto: np.ndarray | None = None  # (users, hidden_dim) float64, L2-normalized
        self._user_stats: np.ndarray | None = None  # (users, 5): n_u, m_dev, s_dev, m_nll, s_nll
        self.train_log: list[dict[str, float]] = []
        self._fitted_frame: pd.DataFrame | None = None
        self._fitted_cache: dict[str, np.ndarray] | None = None
        self.online_states: dict[str, OnlineBehaviorState] = {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A checkpoint written before the empirical-Bayes shrinkage / pluggable backbones existed.
        self.__dict__.update(state)
        for name, value in (("shrink", None), ("user_count", {}), ("_user_index", {}), ("_user_proto", None), ("_user_stats", None)):
            self.__dict__.setdefault(name, value)
        self.__dict__.setdefault("backbone", "dual_gcn_gru")
        self.__dict__.setdefault("shrinkage", {**DEFAULT_SHRINKAGE, "enabled": False, "mode": "role_only"})
        if "mode" not in self.shrinkage:
            self.shrinkage["mode"] = "z_shrink" if self.shrinkage.get("enabled", False) else "role_only"

    # ------------------------------------------------------------------ encoding
    def encode(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Arrays for a frame: M3 inputs, per-head targets and the per-subject chronological order.

        Everything is read positionally, so the frame's index is irrelevant and is left alone
        (resetting it would copy the whole frame: gigabytes for the full stream)."""
        assert self.spec is not None
        feats = encode_m3(df, self.spec)
        host = np.clip(df["host_class"].fillna(0).to_numpy(dtype=np.int64), 0, 4)
        feats["target_host"] = host
        feats["target_sens"] = np.clip(df["asset_sensitivity"].fillna(3).to_numpy(dtype=np.int64), 1, 3) - 1
        feats["target_binary"] = np.stack(
            [df["exfil_channel_flag"].to_numpy(dtype=np.float32), df["is_off_hours"].to_numpy(dtype=np.float32)], axis=1
        )
        feats["role"] = np.clip(feats["cat"][:, 0], 0, len(ROLE_INDEX))
        time = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        order = np.lexsort((time, df["subject_id"].astype(str).to_numpy()))
        feats["order"] = order
        subjects = df["subject_id"].astype(str).to_numpy()[order]
        change = np.flatnonzero(np.r_[True, subjects[1:] != subjects[:-1]])
        feats["starts"] = np.r_[change, len(order)].astype(np.int64)
        return feats

    @staticmethod
    def _groups(feats: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Row indices per subject, each in chronological order."""
        return [feats["order"][a:b] for a, b in zip(feats["starts"], feats["starts"][1:])]

    @staticmethod
    def _batches(groups: list[np.ndarray], *, batch_rows: int = BATCH_ROWS) -> list[list[int]]:
        """Subjects batched so that B * L * L stays bounded (subjects of similar length together)."""
        batches: list[list[int]] = []
        for g in sorted(range(len(groups)), key=lambda i: len(groups[i])):
            if batches and (len(batches[-1]) + 1) * len(groups[g]) <= batch_rows:
                batches[-1].append(g)
            else:
                batches.append([g])
        return batches

    def _pad_batch(self, feats: dict[str, np.ndarray], groups: list[np.ndarray]) -> dict[str, torch.Tensor]:
        length = max(len(g) for g in groups)
        b = len(groups)
        shape = (b, length)
        cat = np.zeros(shape + (6,), dtype=np.int64)
        num = np.zeros(shape + (len(M3_NUMERIC_COLUMNS),), dtype=np.float32)
        data = {"host": np.full(shape, -1, dtype=np.int64), "asset": np.full(shape, -1, dtype=np.int64),
                "valid": np.zeros(shape, dtype=np.float32), "role": np.zeros(shape, dtype=np.int64),
                "t_action": np.full(shape, -1, dtype=np.int64), "t_host": np.zeros(shape, dtype=np.int64),
                "t_sens": np.zeros(shape, dtype=np.int64), "t_binary": np.zeros(shape + (2,), dtype=np.float32)}
        for row, idx in enumerate(groups):
            n = len(idx)
            cat[row, :n], num[row, :n] = feats["cat"][idx], feats["num"][idx]
            data["host"][row, :n], data["asset"][row, :n] = feats["same_host"][idx], feats["same_asset"][idx]
            data["valid"][row, :n], data["role"][row, :n] = 1.0, feats["role"][idx]
            data["t_action"][row, :n], data["t_host"][row, :n] = feats["target"][idx], feats["target_host"][idx]
            data["t_sens"][row, :n], data["t_binary"][row, :n] = feats["target_sens"][idx], feats["target_binary"][idx]
        to = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        return {"cat": to(cat), "num": to(num), "valid": to(data["valid"]), "role": to(data["role"]),
                **{k: to(v) for k, v in data.items() if k not in ("valid", "role")}}

    def _forward(self, batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        out, states = self.net(batch["cat"], batch["num"], batch["host"], batch["asset"], batch["valid"])
        target = {"action": batch["t_action"], "host_class": batch["t_host"], "asset_sensitivity": batch["t_sens"], "binary": batch["t_binary"]}
        return out, states, head_nll(out, target)

    # ------------------------------------------------------------------ training
    def fit(
        self, train_data: M3TrainData, *, epochs: int = 5, batch_size: int = 32, lr: float = 1e-3,
        seed: int = 42, steps_per_epoch: int = 150, samples_per_epoch: int | None = None,
        weight_decay: float = 1e-4,
    ) -> BehaviorTrustModel:
        """Train on random crops of the train partition; fit per-head references (normal events only).

        When `samples_per_epoch` is specified, `steps` scales inversely with `batch_size` so the
        total training sample budget stays invariant across batch sizes. Uses cosine LR decay and
        unsupervised internal holdout NLL checkpointing (strictly inside `train_data.df`).
        """
        df, loss_mask = train_data.df, np.asarray(train_data.loss_mask, dtype=bool)  # positional use only
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = resolve_device(self.device_name)
        # The spec indexes three columns only: masking the whole train partition would copy it
        # (`df[loss_mask]`) for nothing.
        spec_rows = loss_mask if loss_mask.any() else np.ones(len(df), dtype=bool)
        self.spec = fit_feature_spec(df.loc[spec_rows, ["subject_domain", "asset_id", "action_canonical"]])
        feats = self.encode(df)
        groups = self._groups(feats)
        self.net = build_m3_backbone(
            self.backbone,
            self.spec.n_domains, self.spec.n_assets, self.spec.n_actions, hidden_dim=self.hidden_dim,
            causal_only=self.causal_only, explicit_window=self.window_size, implicit_window=self.implicit_window,
        ).to(self.device)
        # (subject, position) pairs whose prediction error may enter the loss.
        eligible = np.array([(g, int(pos)) for g, idx in enumerate(groups) for pos in np.flatnonzero(loss_mask[idx])], dtype=np.int64)
        if not len(eligible):
            raise ValueError("no train-eligible event: check the loss mask")
        steps = max(1, int(round(samples_per_epoch / max(batch_size, 1)))) if samples_per_epoch else steps_per_epoch

        # Fixed internal unlabeled validation crops (strictly from the train partition) for stable checkpointing.
        val_rng = np.random.RandomState(seed + 10_007)
        val_batches: list[tuple[dict[str, torch.Tensor], np.ndarray]] = []
        if epochs >= 2 and len(eligible) >= 16:
            n_val_crops = min(128, max(16, len(eligible) // 50))
            val_rows = []
            for g, pos in eligible[val_rng.randint(0, len(eligible), size=n_val_crops)]:
                idx = groups[g]
                start = int(np.clip(pos - CROP_LENGTH + 1, 0, max(len(idx) - CROP_LENGTH, 0)))
                val_rows.append(idx[start : start + CROP_LENGTH])
            for s in range(0, len(val_rows), max(batch_size, 32)):
                chunk = val_rows[s : s + max(batch_size, 32)]
                pad = np.zeros((len(chunk), max(len(r) for r in chunk)), dtype=bool)
                for row, idx in enumerate(chunk):
                    pad[row, : len(idx)] = loss_mask[idx]
                val_batches.append((self._pad_batch(feats, chunk), pad))

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
        rng = np.random.RandomState(seed)
        self.train_log = []
        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        fit_started = time.perf_counter()
        for epoch in range(epochs):
            self.net.train()
            self.net.tau = max(0.4, 1.0 - 0.1 * epoch)
            totals = {name: 0.0 for name in HEADS}
            for _ in range(steps):
                rows = []
                for g, pos in eligible[rng.randint(0, len(eligible), size=batch_size)]:
                    idx = groups[g]
                    start = int(np.clip(pos - rng.randint(0, CROP_LENGTH), 0, max(len(idx) - CROP_LENGTH, 0)))
                    rows.append(idx[start : start + CROP_LENGTH])
                padded = np.zeros((batch_size, max(len(r) for r in rows)), dtype=bool)
                for row, idx in enumerate(rows):
                    padded[row, : len(idx)] = loss_mask[idx]
                batch = self._pad_batch(feats, rows)
                out, states, nll = self._forward(batch)
                use = batch["valid"] * torch.from_numpy(padded).to(self.device)
                total = use.sum().clamp_min(1.0)
                losses = {name: (nll[name] * use).sum() / total for name in HEADS}
                # Facade-style role alignment: normal states are pulled to their role prototype.
                contrastive = (1.0 - F.cosine_similarity(states, self.net.prototypes[batch["role"]], dim=-1)) * use
                loss = sum(losses.values()) + CONTRASTIVE_WEIGHT * contrastive.sum() / total
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                optimizer.step()
                for name in HEADS:
                    totals[name] += float(losses[name].detach())
            scheduler.step()

            entry = {
                "epoch": epoch + 1,
                **{f"nll_{name}": totals[name] / steps for name in HEADS},
                "tau": self.net.tau,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            if val_batches:
                self.net.eval()
                v_sum, v_cnt = 0.0, 0.0
                with torch.inference_mode():
                    for vb, vpad in val_batches:
                        _, _, vnll = self._forward(vb)
                        vuse = vb["valid"] * torch.from_numpy(vpad).to(self.device)
                        v_sum += float(sum((vnll[name] * vuse).sum() for name in HEADS))
                        v_cnt += float(vuse.sum())
                val_nll = v_sum / max(v_cnt, 1.0)
                entry["train_holdout_nll"] = val_nll
                if val_nll < best_val:
                    best_val = val_nll
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            self.train_log.append(entry)
            if epochs >= 3 and len(df) >= 50_000:
                elapsed = time.perf_counter() - fit_started
                eta = elapsed * (epochs - epoch - 1) / (epoch + 1)
                loss_sum = sum(totals[name] / steps for name in HEADS)
                hold_str = f"{entry['train_holdout_nll']:.3f}" if "train_holdout_nll" in entry else "n/a"
                print(
                    f"  [M3 train] epoch {epoch + 1:2d}/{epochs} | nll={loss_sum:.3f} | holdout={hold_str} | "
                    f"tau={self.net.tau:.2f} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                    flush=True,
                )

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self._fitted_frame = df
        self._fit_references(feats, loss_mask, df["subject_id"].astype(str).to_numpy())
        return self

    # ------------------------------------------------------------------ batch scoring
    def _run_groups(self, feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Score every event of a frame: per-head NLL, role-prototype deviation, history depth, state.

        `states` is the L2-normalized GRU state *after* absorbing each event (steps `<= i` only).
        """
        n = len(feats["target"])
        nll = np.zeros((n, len(HEADS)), dtype=np.float32)
        dev = np.zeros(n, dtype=np.float32)
        depth = np.zeros(n, dtype=np.int32)
        states = np.zeros((n, self.hidden_dim), dtype=np.float32)
        groups = self._groups(feats)
        prototypes = F.normalize(self.net.prototypes, dim=-1)
        self.net.eval()
        row_cap = BATCH_ROWS_CUDA if self.device.type == "cuda" else BATCH_ROWS
        batches = self._batches(groups, batch_rows=row_cap)
        log_progress = n >= 200_000
        score_started = time.perf_counter()
        scored_rows, next_pct = 0, 20
        with torch.inference_mode():
            for batch_ids in batches:
                members = [groups[g] for g in batch_ids]
                batch = self._pad_batch(feats, members)
                _, states_tensor, heads = self._forward(batch)
                per_head = [heads[name] for name in HEADS]
                deviation = 1.0 - (states_tensor * prototypes[batch["role"]]).sum(dim=-1)
                for row, idx in enumerate(members):
                    m = len(idx)
                    for h, values in enumerate(per_head):
                        nll[idx, h] = values[row, :m].float().cpu().numpy()
                    dev[idx] = deviation[row, :m].float().cpu().numpy()
                    states[idx] = states_tensor[row, :m].float().cpu().numpy()
                    depth[idx] = np.arange(m)
                    scored_rows += m
                if log_progress and (scored_rows * 100 // n) >= next_pct:
                    pct = min(100, scored_rows * 100 // n)
                    print(
                        f"  [M3 score] {pct:3d}% ({scored_rows:,} / {n:,} rows) | elapsed={time.perf_counter() - score_started:.1f}s",
                        flush=True,
                    )
                    next_pct = (pct // 20 + 1) * 20
        return {
            "nll": nll, "dev": dev, "depth": depth, "unseen": feats["unseen_action"], "roles": feats["role"],
            "states": states,
        }

    def _fit_references(self, feats: dict[str, np.ndarray], loss_mask: np.ndarray, subjects: np.ndarray) -> None:
        cache = self._run_groups(feats)
        usable = loss_mask & (cache["depth"] >= 1)
        self.ref_nll = np.array([np.percentile(cache["nll"][usable, h], REF_PERCENTILE) for h in range(len(HEADS))])
        dev = cache["dev"]
        self.ref_dev = {}
        for role, name in sorted((v, k) for k, v in ROLE_INDEX.items()):
            rows = usable & (cache["roles"] == role)
            self.ref_dev[name] = float(np.percentile(dev[rows], DEV_REF_PERCENTILE)) if rows.any() else 1.0
        self._fit_shrinkage(cache, usable, subjects)
        self._fitted_cache = cache

    def _fit_shrinkage(self, cache: dict[str, np.ndarray], usable: np.ndarray, subjects: np.ndarray) -> None:
        """Role references and per-user references on usable train events only.

        Supports three modes:
        * `role_only` (`enabled=False`): pure role references (`lam = 0`).
        * `naive_user`: untrimmed per-user mean/std without variance floor (`lam = 1`, ablation baseline).
        * `z_shrink`: 5%-trimmed robust MAD per-user reference with role variance floor & EB shrinkage.
        """
        self.shrink, self.user_count, self._user_index, self._user_proto, self._user_stats = None, {}, {}, None, None
        cfg = self.shrinkage
        mode = str(cfg.get("mode", "z_shrink" if cfg.get("enabled", False) else "role_only"))
        if mode == "role_only" or not cfg["enabled"]:
            return
        dev, roles, states = cache["dev"], cache["roles"], cache["states"]
        risk, _, _ = weighted_risk(cache["nll"], cache["unseen"], self.ref_nll)

        def robust(values: np.ndarray) -> tuple[float, float]:
            median = float(np.median(values))
            return median, max(MAD_TO_STD * float(np.median(np.abs(values - median))), SCALE_FLOOR)

        idx = np.flatnonzero(usable)
        dev_loc, dev_scale, nll_loc, nll_scale = {}, {}, {}, {}
        for role, name in sorted((v, k) for k, v in ROLE_INDEX.items()):
            rows = idx[roles[idx] == role]
            if not len(rows):
                continue
            dev_loc[name], dev_scale[name] = robust(dev[rows])
            nll_loc[name], nll_scale[name] = robust(risk[rows])
        g_dev = robust(dev[idx])
        g_nll = robust(risk[idx])
        self.shrink = {
            "dev_loc": dev_loc, "dev_scale": dev_scale, "nll_loc": nll_loc, "nll_scale": nll_scale,
            "global_dev": g_dev, "global_nll": g_nll,
        }

        users = subjects[idx]
        order = np.argsort(users, kind="stable")
        sorted_users = users[order]
        starts = np.flatnonzero(np.r_[True, sorted_users[1:] != sorted_users[:-1]])
        protos, stats = [], []
        min_events = 2 if mode == "naive_user" else int(cfg["min_user_events"])
        for a, b in zip(starts, np.r_[starts[1:], len(order)]):
            n_u = b - a
            if n_u < min_events:
                continue
            rows = idx[order[a:b]]
            names, counts = np.unique(roles[rows], return_counts=True)
            role = INDEX_ROLE.get(int(names[np.argmax(counts)]), "")
            if mode == "naive_user":
                # Ablation: no trimming, no variance floor, pure user sample mean/std (lam = 1).
                hidden = states[rows].astype(np.float64)
                proto = hidden.mean(axis=0)
                norm = float(np.linalg.norm(proto))
                proto = proto / norm if norm > 1e-12 else proto
                d_user = 1.0 - (hidden * proto).sum(axis=1)
                m_dev = float(d_user.mean())
                s_dev = max(float(d_user.std()), SCALE_FLOOR)
                r_user = risk[rows]
                m_nll = float(r_user.mean())
                s_nll = max(float(r_user.std()), SCALE_FLOOR)
            else:
                keep = int(np.ceil(cfg["trim_q"] * n_u))
                trimmed = rows[np.argsort(dev[rows], kind="stable")[:keep]]  # drop the 5% most role-deviating
                hidden = states[trimmed].astype(np.float64)
                proto = hidden.mean(axis=0)
                norm = float(np.linalg.norm(proto))
                proto = proto / norm if norm > 1e-12 else proto
                d_user = 1.0 - (hidden * proto).sum(axis=1)
                m_dev, s_dev = robust(d_user)
                s_dev = max(s_dev, cfg["dev_std_floor"] * dev_scale.get(role, g_dev[1]))
                low = rows[np.argsort(risk[rows], kind="stable")[:keep]]  # ... and the 5% highest-NLL
                m_nll, s_nll = robust(risk[low])
                s_nll = max(s_nll, cfg["nll_std_floor"] * nll_scale.get(role, g_nll[1]))
            self.user_count[str(sorted_users[a])] = int(n_u)
            self._user_index[str(sorted_users[a])] = len(protos)
            protos.append(proto)
            stats.append((n_u, m_dev, s_dev, m_nll, s_nll))
        self._user_proto = np.array(protos, dtype=np.float64).reshape(len(protos), self.hidden_dim)
        self._user_stats = np.array(stats, dtype=np.float64).reshape(len(stats), 5)

    def risk_terms(
        self, nll: np.ndarray, dev: np.ndarray, states: np.ndarray | None, unseen: np.ndarray,
        roles_str: np.ndarray, subjects: np.ndarray, *, roles: RowLookup | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(nll_ratio, deviation_ratio)` of scored rows: plain role ratios, or shrunk in z-space.

        The same vectorized formula serves any number of rows, so the batch scorer and the
        single-request path (one row) agree bit for bit on identical inputs; on the full stream the
        per-row laws run in passes of `RISK_ROWS` rows (`weighted_risk`, the prototype deviation).
        """
        assert self.ref_nll is not None
        roles = roles if roles is not None else RowLookup(roles_str)
        risk, _, _ = weighted_risk(nll, unseen, self.ref_nll)
        ref_dev = roles(self.ref_dev, 1.0)
        # No profiled user (nobody reached `min_user_events`): the plain role ratios, as without shrinkage.
        if self.shrink is None or states is None or not self._user_index:
            return risk, np.asarray(dev, dtype=np.float64) / np.maximum(ref_dev, 1e-6)
        cfg, tab = self.shrinkage, self.shrink
        rows = RowLookup(subjects)(self._user_index, -1, dtype=np.int64)
        profiled = rows >= 0
        safe = np.where(profiled, rows, 0)
        stats = self._user_stats[safe]
        n_u = np.where(profiled, stats[:, 0], 0.0)  # an unseen user has `n_u = 0` -> `lam = 0`
        mode = str(cfg.get("mode", "z_shrink"))
        if mode == "naive_user":
            lam = np.where(profiled, 1.0, 0.0)
            alpha_dev, alpha_nll = 1.0, 1.0
        else:
            lam = n_u / (n_u + cfg["kappa"])
            alpha_dev, alpha_nll = float(cfg["alpha_dev"]), float(cfg["alpha_nll"])
        d_user = np.zeros(len(dev), dtype=np.float64)
        if profiled.any():
            hit = np.flatnonzero(profiled)
            # Passes of `RISK_ROWS` profiled rows: the `(rows, hidden_dim)` float64 state, prototype
            # and product blocks are 64 MB each instead of gigabytes for the whole stream at once.
            for start in range(0, len(hit), RISK_ROWS):
                part = hit[start : start + RISK_ROWS]
                d_user[part] = 1.0 - (np.asarray(states[part], dtype=np.float64) * self._user_proto[safe[part]]).sum(axis=1)

        def role_reference(loc: dict[str, float], scale: dict[str, float], glob: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
            return roles(loc, glob[0]), roles(scale, glob[1])

        loc, scale = role_reference(tab["dev_loc"], tab["dev_scale"], tab["global_dev"])
        dev_eff = z_space_shrink(dev, d_user, alpha_dev * lam, loc, scale, stats[:, 1], stats[:, 2])
        loc, scale = role_reference(tab["nll_loc"], tab["nll_scale"], tab["global_nll"])
        # Unseen action class: the action head is skipped, so the user's NLL reference would not match.
        weight_nll = alpha_nll * lam * np.where(np.asarray(unseen, dtype=bool), 0.0, 1.0)
        risk = z_space_shrink(risk, risk, weight_nll, loc, scale, stats[:, 3], stats[:, 4])
        return risk, dev_eff / np.maximum(ref_dev, 1e-6)

    def _trust(
        self, nll: np.ndarray, dev: np.ndarray, depth: np.ndarray, unseen: np.ndarray, roles_str: np.ndarray,
        *, subjects: np.ndarray | None = None, states: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        risk, ratio, _ = weighted_risk(nll, unseen, self.ref_nll)
        roles = RowLookup(roles_str)
        if self.shrink is None or subjects is None:
            risk, dev_ratio = risk, dev / np.maximum(roles(self.ref_dev, 1.0), 1e-6)
        else:
            risk, dev_ratio = self.risk_terms(nll, dev, states, unseen, roles_str, subjects, roles=roles)
        trust = np.exp(-(0.9 * risk + DEVIATION_WEIGHT * np.clip(dev_ratio, 0.0, None)))
        confidence = np.clip(0.3 + 0.7 * np.sqrt(depth / 10.0), 0.0, 1.0)
        confidence = np.where(unseen, confidence * UNSEEN_ACTION_CONFIDENCE, confidence)
        return trust, confidence, {"nll_ratio": risk, "head_nll_ratio": ratio, "deviation_ratio": dev_ratio}

    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        raise NotImplementedError("M3 scores whole frames (it needs subject and time order): use score_frame")

    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        """Vectorized scoring. `context["history"]` = the subject's earlier events (optional)."""
        history = (context or {}).get("history")
        roles_str = df["subject_role_tier"].astype(str).to_numpy()
        subjects = df["subject_id"].astype(str).to_numpy()
        if history is not None and len(history):
            combined = pd.concat([history, df], ignore_index=True)
            cache = self._run_groups(self.encode(combined))
            cache = {k: v[len(history) :] for k, v in cache.items()}
        elif (
            self._fitted_cache is not None and self._fitted_frame is not None and len(df) == len(self._fitted_frame)
            and np.array_equal(df["timestamp"].to_numpy(), self._fitted_frame["timestamp"].to_numpy())
        ):  # the train frame itself (compared by values: its index may be anything)
            cache = self._fitted_cache
        else:
            cache = self._run_groups(self.encode(df))
        trust, confidence, extras = self._trust(
            cache["nll"], cache["dev"], cache["depth"], cache["unseen"], roles_str,
            subjects=subjects, states=cache["states"],
        )
        unseen = cache["unseen"]
        # The strictly causal hidden state of every event (steps `<= t`), for the joint channel.
        extras["state_vec"] = cache["states"]
        scores = FrameScores(
            trust=trust, confidence=confidence, hard_gate=np.zeros(len(trust), dtype=bool),
            extras=extras,
        )
        scores.add_reason(unseen, "m3_unseen_action_class_context_heads_only")
        scores.add_reason(~unseen & (extras["nll_ratio"] > LOW_LIKELIHOOD_RATIO), "m3_low_likelihood_event")
        scores.add_reason(extras["deviation_ratio"] > LOW_LIKELIHOOD_RATIO, "m3_role_baseline_deviation")
        return scores
