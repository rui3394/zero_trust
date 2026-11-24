"""M3: Causal DualGCN + Unidirectional GRU behavior model + Facade normal baseline deviation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from zt_engine.data.graph_builder import explicit_causal_adjacency
from zt_engine.models.base import BaseTrustModel, FrameScores
from zt_engine.models.features import (
    DEV_REF_PERCENTILE,
    M3_RAW_INPUT_COLUMNS,
    NLL_REF_PERCENTILE,
    ROLE_INDEX,
    EventWindows,
    FeatureSpec,
    build_windows,
    encode_m3,
    fit_feature_spec,
)
from zt_engine.schema import M3_FEATURE_COLUMNS, M3_NUMERIC_COLUMNS, find_leaking_columns

# Anti-leakage guard: the whitelist is validated at import time so a renamed column can never
# smuggle `eval_*`, cheat words, metadata tokens or the device/Wazuh alert channel into M3.
assert find_leaking_columns(M3_FEATURE_COLUMNS) == [], find_leaking_columns(M3_FEATURE_COLUMNS)
assert "device_alert_level" not in M3_FEATURE_COLUMNS

EMBEDDING_SIZES = (4, 4, 8, 2, 3, 8)  # role, domain, action, sensitivity, host_class, asset_cluster
NLL_WEIGHT = 0.9
DEVIATION_WEIGHT = 0.6
UNSEEN_ACTION_TRUST = 0.5
UNSEEN_ACTION_CONFIDENCE = 0.15
INFERENCE_BATCH = 256
LOW_LIKELIHOOD_RATIO = 2.0


@dataclass
class M3TrainData:
    """Full chronological context frame plus the positions that may contribute to the loss."""

    df: pd.DataFrame
    loss_mask: np.ndarray


class CausalDualGCNGRU(nn.Module):
    """Explicit (causal) + implicit (Gumbel-Softmax, causal-masked) 2-layer GCNs -> gate -> GRU.

    Every quantity at step `i` is a function of steps `<= i` only: the explicit adjacency is
    exactly zero above the diagonal, the implicit attention may only attend to keys `j <= i`, and
    the recurrence is unidirectional. `causal_only=False` is the ablation control group (full
    attention + bidirectional recurrence, i.e. the Bi-LSTM `<MASK>`-style future peeking).
    """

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
    ) -> None:
        super().__init__()
        self.causal_only = causal_only
        self.tau = 1.0
        sizes = (len(ROLE_INDEX) + 1, n_domains, n_actions + 1, 4, 6, n_assets)  # +1 = unknown index
        self.embeddings = nn.ModuleList([nn.Embedding(size, dim) for size, dim in zip(sizes, EMBEDDING_SIZES)])
        self.num_proj = nn.Linear(n_numeric, 8)
        self.in_proj = nn.Linear(sum(EMBEDDING_SIZES) + 8, hidden_dim)
        self.explicit_1 = nn.Linear(hidden_dim, gcn_dim)
        self.explicit_2 = nn.Linear(gcn_dim, gcn_dim)
        self.query = nn.Linear(hidden_dim, 16, bias=False)
        self.key = nn.Linear(hidden_dim, 16, bias=False)
        self.implicit_1 = nn.Linear(hidden_dim, gcn_dim)
        self.implicit_2 = nn.Linear(gcn_dim, gcn_dim)
        self.fuse_gate = nn.Linear(2 * gcn_dim, gcn_dim)
        self.norm = nn.LayerNorm(gcn_dim)
        self.gru = nn.GRU(gcn_dim, hidden_dim, batch_first=True, bidirectional=not causal_only)
        self.bi_proj = nn.Linear(2 * hidden_dim, hidden_dim) if not causal_only else nn.Identity()
        self.init_state = nn.Parameter(torch.zeros(hidden_dim))
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, n_actions)

    def forward(
        self,
        cat: torch.Tensor,
        num: torch.Tensor,
        target: torch.Tensor,
        same_host: torch.Tensor,
        same_asset: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-step NLL of `a_i` under the prediction made from steps `< i`, and states."""
        x = torch.tanh(
            self.in_proj(torch.cat([emb(cat[:, :, i]) for i, emb in enumerate(self.embeddings)] + [self.num_proj(num)], dim=-1))
        )
        explicit = F.relu(torch.bmm(explicit_causal_adjacency(same_host, same_asset, valid), self.explicit_1(x)))
        explicit = F.relu(torch.bmm(explicit_causal_adjacency(same_host, same_asset, valid), self.explicit_2(explicit)))

        logits = torch.bmm(self.query(x), self.key(x).transpose(1, 2)) / (self.query.out_features ** 0.5)
        n = x.shape[1]
        index = torch.arange(n, device=x.device)
        allowed = (index[None, :] <= index[:, None]) if self.causal_only else torch.ones(n, n, device=x.device)
        logits = logits.masked_fill(allowed[None] == 0, -1e9).masked_fill(valid[:, None, :] == 0, -1e9)
        implicit_adj = F.gumbel_softmax(logits, tau=self.tau, dim=-1) if self.training else torch.softmax(logits, dim=-1)
        implicit = F.relu(torch.bmm(implicit_adj, self.implicit_1(x)))
        implicit = F.relu(torch.bmm(implicit_adj, self.implicit_2(implicit)))

        gate = torch.sigmoid(self.fuse_gate(torch.cat([explicit, implicit], dim=-1)))
        h = self.norm(gate * explicit + (1.0 - gate) * implicit)
        states, _ = self.gru(h)
        states = self.bi_proj(states)
        next_logits = self.decoder(states)
        first = self.decoder(torch.tanh(self.init_proj(self.init_state)))[None, None, :].expand(x.shape[0], 1, -1)
        prev_logits = torch.cat([first, next_logits[:, :-1]], dim=1)
        nll = F.cross_entropy(prev_logits.reshape(-1, prev_logits.shape[-1]), target.reshape(-1), ignore_index=-1, reduction="none")
        nll = nll.view_as(target).masked_fill(valid == 0, 0.0)
        return nll, F.normalize(states, dim=-1)


def resolve_device(device: str) -> torch.device:
    """`auto` resolves to CUDA when available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BehaviorTrustModel(BaseTrustModel):
    """Online causal DualGCN+GRU behavior evaluator with role-conditioned normal baseline comparison.

    Anti-leakage guarantees:
        - `causal_only=True` enforces strictly unidirectional recurrence and lower-triangular
          explicit/implicit attention masks (zero future peeking).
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
        window_size: int = 50,
        hidden_dim: int = 32,
        device: str = "auto",
    ) -> None:
        if allow_cheat_words:
            raise ValueError(
                "allow_cheat_words=True is not supported: the canonical Parquet never stores "
                "Wikileaks/Dropbox/keylogger/Jobs tokens, so there is nothing to switch on."
            )
        self.causal_only = causal_only
        self.allow_cheat_words = allow_cheat_words
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.device_name = device
        self.device = resolve_device(device)
        self.spec: FeatureSpec | None = None
        self.net: CausalDualGCNGRU | None = None
        self.centroids: np.ndarray | None = None
        self.train_log: list[dict[str, float]] = []
        self._fitted_frame: pd.DataFrame | None = None
        self._fitted_cache: dict[str, np.ndarray] | None = None

    # ------------------------------------------------------------------ training
    def fit(self, train_data: M3TrainData, *, epochs: int = 5, batch_size: int = 128, lr: float = 1e-3, seed: int = 42) -> BehaviorTrustModel:
        """Train the causal DualGCN + GRU on normal train-split positions and fit Facade centroids."""
        df, loss_mask = train_data.df, np.asarray(train_data.loss_mask, dtype=bool)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = resolve_device(self.device_name)
        self.spec = fit_feature_spec(df[loss_mask])
        feats = encode_m3(df, self.spec)
        windows = build_windows(df, window_size=self.window_size)

        self.net = CausalDualGCNGRU(
            self.spec.n_domains, self.spec.n_assets, self.spec.n_actions,
            hidden_dim=self.hidden_dim, causal_only=self.causal_only,
        ).to(self.device)
        window_of = windows.window_of_event()
        train_ids = np.unique(window_of[loss_mask])

        def batches(ids: np.ndarray, step: int):
            for start in range(0, len(ids), step):
                yield self._padded(feats, windows, ids[start : start + step], loss_mask if ids is train_ids else None)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        rng = np.random.RandomState(seed)
        self.train_log = []
        for epoch in range(epochs):
            self.net.train()
            self.net.tau = max(0.3, 1.0 - 0.2 * epoch)
            order = rng.permutation(train_ids)
            total, count = 0.0, 0
            for tensors in batches(order, batch_size):
                cat, num, target, host, asset, valid, use = (t.to(self.device) for t in tensors)
                nll, _ = self.net(cat, num, target, host, asset, valid)
                loss = (nll * use).sum() / use.sum().clamp_min(1.0)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                optimizer.step()
                total += float(nll.detach()[use > 0].sum())
                count += int(use.sum())
            self.train_log.append({"epoch": epoch + 1, "train_nll": total / max(count, 1), "tau": self.net.tau})

        self._fitted_frame = df
        self._fitted_cache = self._run(feats, windows)
        self._fit_references(feats, self._fitted_cache, loss_mask)
        return self

    def _padded(self, feats: dict[str, np.ndarray], windows: EventWindows, ids: np.ndarray, loss_mask: np.ndarray | None):
        lens = np.diff(windows.offsets)[ids]
        n = int(lens.max())
        b = len(ids)
        cat = np.zeros((b, n, 6), dtype=np.int64)
        num = np.zeros((b, n, len(M3_NUMERIC_COLUMNS)), dtype=np.float32)
        target = np.full((b, n), -1, dtype=np.int64)
        host = np.full((b, n), -1, dtype=np.int64)
        asset = np.full((b, n), -1, dtype=np.int64)
        valid = np.zeros((b, n), dtype=np.float32)
        use = np.zeros((b, n), dtype=np.float32)
        for row, w in enumerate(ids):
            idx = windows.order[windows.offsets[w] : windows.offsets[w + 1]]
            length = len(idx)
            cat[row, :length] = feats["cat"][idx]
            num[row, :length] = feats["num"][idx]
            target[row, :length] = feats["target"][idx]
            host[row, :length] = feats["same_host"][idx]
            asset[row, :length] = feats["same_asset"][idx]
            valid[row, :length] = 1.0
            use[row, :length] = (feats["target"][idx] >= 0) & (loss_mask[idx] if loss_mask is not None else True)
        return tuple(torch.from_numpy(a) for a in (cat, num, target, host, asset, valid, use))

    def _run(self, feats: dict[str, np.ndarray], windows: EventWindows) -> dict[str, np.ndarray]:
        self.net.eval()
        n_events = len(feats["target"])
        nll = np.zeros(n_events, dtype=np.float32)
        state = np.zeros((n_events, self.hidden_dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, windows.n_windows, INFERENCE_BATCH):
                ids = np.arange(start, min(start + INFERENCE_BATCH, windows.n_windows))
                cat, num, target, host, asset, valid, _ = (t.to(self.device) for t in self._padded(feats, windows, ids, None))
                out_nll, out_state = self.net(cat, num, target, host, asset, valid)
                for row, w in enumerate(ids):
                    idx = windows.order[windows.offsets[w] : windows.offsets[w + 1]]
                    nll[idx] = out_nll[row, : len(idx)].cpu().numpy()
                    state[idx] = out_state[row, : len(idx)].cpu().numpy()
        return {"nll": nll, "state": state, "position": windows.position_of_event()}

    def _fit_references(self, feats: dict[str, np.ndarray], cache: dict[str, np.ndarray], loss_mask: np.ndarray) -> None:
        assert self.spec is not None
        usable = loss_mask & ~feats["unseen_action"] & (cache["position"] >= 1)
        self.spec.ref_nll = float(np.percentile(cache["nll"][usable], NLL_REF_PERCENTILE)) if usable.any() else 1.0
        roles = feats["cat"][:, 0]
        centered = usable & (cache["position"] >= 3)
        self.centroids = np.zeros((len(ROLE_INDEX) + 1, self.hidden_dim), dtype=np.float32)
        for role in range(1, len(ROLE_INDEX) + 1):
            rows = centered & (roles == role)
            if rows.any():
                self.centroids[role] = cache["state"][rows].mean(axis=0)
        self.centroids[0] = cache["state"][centered].mean(axis=0) if centered.any() else 0.0
        self.centroids = self.centroids / np.linalg.norm(self.centroids, axis=1, keepdims=True).clip(1e-6)
        dev = self._deviation(cache["state"], roles)
        self.spec.ref_dev = {}
        for role, name in sorted((v, k) for k, v in ROLE_INDEX.items()):
            rows = usable & (roles == role)
            self.spec.ref_dev[name] = float(np.percentile(dev[rows], DEV_REF_PERCENTILE)) if rows.any() else 1.0

    def _deviation(self, state: np.ndarray, roles: np.ndarray) -> np.ndarray:
        return 1.0 - np.einsum("nd,nd->n", state, self.centroids[roles])

    # ------------------------------------------------------------------ scoring
    def _raw(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        assert self.spec is not None and self.net is not None
        feats = encode_m3(df, self.spec)
        cache = self._run(feats, build_windows(df, window_size=self.window_size))
        return {**cache, "unseen_action": feats["unseen_action"], "roles": feats["cat"][:, 0]}

    def raw_scores(self, df: pd.DataFrame, history: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
        """Per-event NLL / baseline deviation / position; `history` supplies prior events of the subject."""
        if history is not None and len(history):
            combined = pd.concat([history[self._columns(df)], df[self._columns(df)]], ignore_index=True)
            raw = self._raw(combined)
            return {k: v[-len(df) :] for k, v in raw.items()}
        if self._fitted_frame is not None and df is self._fitted_frame and self._fitted_cache is not None:
            feats_roles = np.clip(
                df["subject_role_tier"].astype(str).map(ROLE_INDEX).fillna(0).to_numpy(dtype=np.int64), 0, len(ROLE_INDEX)
            )
            return {**self._fitted_cache, "unseen_action": ~df["action_canonical"].astype(str).isin(self.spec.action_index), "roles": feats_roles}
        return self._raw(df.reset_index(drop=True))

    @staticmethod
    def _columns(df: pd.DataFrame) -> list[str]:
        """Raw frame columns M3 reads (see `M3_RAW_INPUT_COLUMNS`)."""
        return [c for c in M3_RAW_INPUT_COLUMNS if c in df.columns]

    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        raw = self.raw_scores(df, (context or {}).get("history"))
        assert self.spec is not None
        ref_dev = np.array([self.spec.ref_dev.get(role, 1.0) for role in df["subject_role_tier"].astype(str)], dtype=np.float64)
        nll_ratio = raw["nll"] / max(self.spec.ref_nll, 1e-6)
        dev_ratio = self._deviation(raw["state"], raw["roles"]) / np.maximum(ref_dev, 1e-6)
        trust = np.exp(-(NLL_WEIGHT * nll_ratio + DEVIATION_WEIGHT * np.clip(dev_ratio, 0.0, None)))
        position = raw["position"]
        confidence = np.where(position == 0, 0.3, np.where(position < 5, 0.6, 0.9))
        unseen = raw["unseen_action"]
        scores = FrameScores(
            trust=np.where(unseen, UNSEEN_ACTION_TRUST, trust),
            confidence=np.where(unseen, UNSEEN_ACTION_CONFIDENCE, confidence),
            hard_gate=np.zeros(len(df), dtype=bool),
            reasons=[[] for _ in range(len(df))],
            extras={"nll": raw["nll"], "nll_ratio": nll_ratio, "deviation_ratio": dev_ratio},
        )
        scores.add_reason(unseen, "m3_unseen_action_class_no_train_baseline")
        scores.add_reason(~unseen & (nll_ratio > LOW_LIKELIHOOD_RATIO), "m3_low_likelihood_next_action")
        scores.add_reason(~unseen & (dev_ratio > LOW_LIKELIHOOD_RATIO), "m3_role_baseline_deviation")
        return scores
