"""Full GIDS-Eval (ACM CCS'26) Graph Baselines on LANL 2015 (58-Day Unfiltered LMDEval Protocol).

Implements all five graph-based detectors from GIDS-Eval (ACM CCS'26 Table 1 & Table 2) under the
EXACT same unfiltered 58-day streaming protocol (`LMDEval` / `AuthBench`) as `run_lanl2015_eval.py`:
  1. `euler_ndss22`     — Euler (NDSS'22): 2-layer sparse GCN + GRU + inner-product link predictor
  2. `argus_auth_sp24`  — ARGUS-Auth (IEEE S&P'24): edge-attributed MPNN + GRU + Focal AP decoder
                          (uses 6 auth edge attributes; omits broken Day-29 `flows.txt`)
  3. `vgrnn_neurips19`  — VGRNN (NeurIPS'19 / GIDS-Eval): Variational GCN + GRU with prior/posterior
                          Gaussian latents + KL divergence + adjacency link reconstruction
  4. `pikachu_asiaccs22`— Pikachu (ASIACCS'22 / GIDS-Eval): 2-hop random-walk structural embeddings +
                          GRU temporal autoencoder + link predictor
  5. `anomal_e_tifs22`  — Anomal-E (IEEE TIFS'22 / GIDS-Eval): Static edge-aware GraphSAGE + Deep
                          Graph Infomax (DGI) contrastive encoder + IsolationForest edge detector

Anti-leakage & fair-evaluation invariants:
  - Input: ALL remote `LogOn` events (`data/processed_lanl/days/day_00..day_57.parquet`), zero NTLM
    filtering, zero account dropping, zero benign downsampling.
  - Strict chronological split (0 redteam in Train & Val):
      Train: 0 .. 126,000 s (hourly snapshots 0..34)
      Val:   126,000 .. 150,885 s (hourly snapshots 35..41, strictly truncated at t < 150,885 s)
      Test:  150,885 s .. Day 58 end (56.25 days, including Day 31-58 pure-benign drift)
  - Causal snapshot scoring + fair event-level back-projection:
      Every test event `(sh, dh)` in hour `h` is scored strictly using state `H_{h-1}` evolved up
      to hour `h-1` (zero future leakage), and evaluated at event granularity via `StreamingRankCollector`.

Usage:
    python scripts/run_lanl2015_graph_baselines.py --work-dir data/processed_lanl --out outputs/paper_rcad_lanl_full58
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_lanl2015_eval import StreamingRankCollector  # noqa: E402
from zt_engine.data.cohorts import OperationalCohortInferrer  # noqa: E402
from zt_engine.etl.lanl_adapter import (  # noqa: E402
    DEFAULT_TRAIN_END_SEC,
    DEFAULT_VAL_END_SEC,
    SECONDS_PER_DAY,
)
from zt_engine.schema import RoleTier  # noqa: E402


def _if_jobs() -> int:
    raw = os.environ.get("ZT_IF_JOBS") or os.environ.get("OMP_NUM_THREADS")
    if raw and raw.isdigit() and int(raw) > 0:
        return int(raw)
    return min(12, os.cpu_count() or 1)


# ---------------------------------------------------------------------------
# Snapshot Extraction Helpers (strictly per-hour directed host graphs)
# ---------------------------------------------------------------------------
def build_hour_snapshot(
    df_hr: pd.DataFrame,
    n_hosts: int,
    ntlm_id: int,
    kerb_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate one hour of remote LogOn events into:
      - uniq_sh, uniq_dh: unique directed edges `(sh, dh)`
      - edge_attr: `(E, 6)` float32 edge attributes
      - node_feat: `(n_hosts, 4)` float32 structural node features
    """
    if df_hr.empty:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 6), dtype=np.float32),
            np.zeros((n_hosts, 4), dtype=np.float32),
        )
    sh = df_hr["src_host_id"].to_numpy(dtype=np.int64)
    dh = df_hr["dst_host_id"].to_numpy(dtype=np.int64)
    su = df_hr["src_user_id"].to_numpy(dtype=np.int64)
    du = df_hr["dst_user_id"].to_numpy(dtype=np.int64)
    at = df_hr["auth_type_id"].to_numpy(dtype=np.int64)
    ok = df_hr["is_success"].to_numpy(dtype=bool)

    keys = (sh << 24) | dh
    uniq_keys, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
    e = len(uniq_keys)
    u_sh = uniq_keys >> 24
    u_dh = uniq_keys & 0xFFFFFF

    cnt_f = cnts.astype(np.float64)
    is_ntlm = (at == ntlm_id).astype(np.float64)
    is_kerb = (at == kerb_id).astype(np.float64)
    is_fail = (~ok).astype(np.float64)
    is_sw = (su != du).astype(np.float64)

    f_ntlm = np.bincount(inv, weights=is_ntlm, minlength=e) / np.maximum(cnt_f, 1.0)
    f_kerb = np.bincount(inv, weights=is_kerb, minlength=e) / np.maximum(cnt_f, 1.0)
    f_fail = np.bincount(inv, weights=is_fail, minlength=e) / np.maximum(cnt_f, 1.0)
    f_sw = np.bincount(inv, weights=is_sw, minlength=e) / np.maximum(cnt_f, 1.0)
    eu_pairs = (inv.astype(np.int64) << 24) | su
    uniq_eu = np.unique(eu_pairs)
    u_per_e = np.bincount(uniq_eu >> 24, minlength=e).astype(np.float64)

    edge_attr = np.column_stack(
        [
            np.log1p(cnt_f),
            f_ntlm,
            f_kerb,
            f_fail,
            f_sw,
            np.log1p(u_per_e),
        ]
    ).astype(np.float32)

    out_deg = np.bincount(u_sh, minlength=n_hosts).astype(np.float32)
    in_deg = np.bincount(u_dh, minlength=n_hosts).astype(np.float32)
    ev_out = np.bincount(sh, minlength=n_hosts).astype(np.float32)
    ev_in = np.bincount(dh, minlength=n_hosts).astype(np.float32)
    node_feat = np.column_stack(
        [
            np.log1p(out_deg),
            np.log1p(in_deg),
            np.log1p(ev_out),
            np.log1p(ev_in),
        ]
    ).astype(np.float32)
    return u_sh, u_dh, edge_attr, node_feat


def build_normalized_adj(u_sh: np.ndarray, u_dh: np.ndarray, n_hosts: int, *, row_norm: bool = False) -> torch.Tensor:
    """Sparse adjacency with self-loops (`D^{-1/2} A D^{-1/2}` by default, or `D^{-1} A` for random-walk / GraphSAGE)."""
    self_idx = np.arange(n_hosts, dtype=np.int64)
    if len(u_sh) > 0:
        src = np.concatenate([u_sh, u_dh, self_idx])
        dst = np.concatenate([u_dh, u_sh, self_idx])
    else:
        src = self_idx
        dst = self_idx
    deg = np.bincount(src, minlength=n_hosts).astype(np.float32)
    if row_norm:
        vals = 1.0 / np.maximum(deg[src], 1.0)
    else:
        inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1.0))
        vals = inv_sqrt[src] * inv_sqrt[dst]
    indices = torch.from_numpy(np.vstack([src, dst]))
    values = torch.from_numpy(vals)
    return torch.sparse_coo_tensor(indices, values, size=(n_hosts, n_hosts)).coalesce()


def _aggregate_incident_edges(u_sh: np.ndarray, u_dh: np.ndarray, edge_attr: np.ndarray, n_hosts: int) -> np.ndarray:
    edge_in = edge_attr.shape[1] if edge_attr.ndim == 2 else 6
    node_edge = np.zeros((n_hosts, edge_in), dtype=np.float32)
    if len(u_sh) > 0:
        deg = np.zeros(n_hosts, dtype=np.float32)
        np.add.at(node_edge, u_sh, edge_attr)
        np.add.at(node_edge, u_dh, edge_attr)
        np.add.at(deg, u_sh, 1.0)
        np.add.at(deg, u_dh, 1.0)
        node_edge /= np.maximum(deg[:, None], 1.0)
    return node_edge


# ---------------------------------------------------------------------------
# 1. Euler (King & Huang, NDSS 2022) — 2-Layer Sparse GCN + GRU + Dot Decoder
# ---------------------------------------------------------------------------
class EulerDynamicGNN(nn.Module):
    def __init__(self, n_hosts: int, node_in: int = 4, emb_dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.host_emb = nn.Embedding(n_hosts, emb_dim)
        nn.init.normal_(self.host_emb.weight, mean=0.0, std=0.1)
        self.gcn1 = nn.Linear(node_in + emb_dim, hidden)
        self.gcn2 = nn.Linear(hidden, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.hidden = hidden

    def step(self, adj: torch.Tensor, node_feat: torch.Tensor, prev_h: torch.Tensor) -> torch.Tensor:
        x = torch.cat([node_feat, self.host_emb.weight], dim=1)
        h = F.relu(torch.sparse.mm(adj, self.gcn1(x)))
        z = F.relu(torch.sparse.mm(adj, self.gcn2(h)))
        return self.gru(z, prev_h)

    @staticmethod
    def edge_logits(h_state: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        return (h_state[src] * h_state[dst]).sum(dim=1)


# ---------------------------------------------------------------------------
# 2. ARGUS-Auth (Xu et al., IEEE S&P 2024) — Edge-Attributed Dynamic GNN + Focal AP Decoder
# ---------------------------------------------------------------------------
class ARGUSAuthDynamicGNN(nn.Module):
    def __init__(self, n_hosts: int, node_in: int = 4, edge_in: int = 6, emb_dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.host_emb = nn.Embedding(n_hosts, emb_dim)
        nn.init.normal_(self.host_emb.weight, mean=0.0, std=0.1)
        self.gcn1 = nn.Linear(node_in + emb_dim + edge_in, hidden)
        self.gcn2 = nn.Linear(hidden, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.edge_dec = nn.Sequential(
            nn.Linear(hidden * 3 + edge_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.hidden = hidden
        self.n_hosts = n_hosts

    def step(
        self,
        adj: torch.Tensor,
        node_feat: torch.Tensor,
        node_edge_t: torch.Tensor,
        prev_h: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([node_feat, self.host_emb.weight, node_edge_t], dim=1)
        h = F.relu(torch.sparse.mm(adj, self.gcn1(x)))
        z = F.relu(torch.sparse.mm(adj, self.gcn2(h)))
        return self.gru(z, prev_h)

    def edge_logits(self, h_state: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        hs = h_state[src]
        hd = h_state[dst]
        return self.edge_dec(torch.cat([hs, hd, hs * hd, edge_attr], dim=1)).squeeze(-1)


# ---------------------------------------------------------------------------
# 3. VGRNN (Hajiramezanali et al., NeurIPS 2019 / GIDS-Eval CCS'26)
# ---------------------------------------------------------------------------
class VGRNNDynamic(nn.Module):
    """Variational Graph Recurrent Neural Network: prior from H_{t-1}, posterior GCN([X_t, H_{t-1}]), KL + link loss."""

    def __init__(self, n_hosts: int, node_in: int = 4, emb_dim: int = 16, hidden: int = 32, z_dim: int = 16) -> None:
        super().__init__()
        self.host_emb = nn.Embedding(n_hosts, emb_dim)
        nn.init.normal_(self.host_emb.weight, mean=0.0, std=0.1)
        self.prior_mu = nn.Linear(hidden, z_dim)
        self.prior_logvar = nn.Linear(hidden, z_dim)
        self.enc_base = nn.Linear(node_in + emb_dim + hidden, hidden)
        self.enc_mu = nn.Linear(hidden, z_dim)
        self.enc_logvar = nn.Linear(hidden, z_dim)
        self.gru = nn.GRUCell(z_dim + hidden, hidden)
        self.hidden = hidden
        self.z_dim = z_dim

    def prior_params(self, prev_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.prior_mu(prev_h), torch.clamp(self.prior_logvar(prev_h), -6.0, 2.0)

    def forward_step(
        self, adj: torch.Tensor, node_feat: torch.Tensor, prev_h: torch.Tensor, *, sample: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_mu, p_lv = self.prior_params(prev_h)
        x = torch.cat([node_feat, self.host_emb.weight, prev_h], dim=1)
        h_gcn = F.relu(torch.sparse.mm(adj, self.enc_base(x)))
        q_mu = torch.sparse.mm(adj, self.enc_mu(h_gcn))
        q_lv = torch.clamp(torch.sparse.mm(adj, self.enc_logvar(h_gcn)), -6.0, 2.0)
        if sample and self.training:
            z = q_mu + torch.randn_like(q_mu) * torch.exp(0.5 * q_lv)
        else:
            z = q_mu
        # Closed-form KL(N(q_mu, q_var) || N(p_mu, p_var))
        kl = 0.5 * (p_lv - q_lv + (torch.exp(q_lv) + (q_mu - p_mu) ** 2) / torch.exp(p_lv) - 1.0).mean()
        next_h = self.gru(torch.cat([z, h_gcn], dim=1), prev_h)
        return next_h, p_mu, kl

    @staticmethod
    def edge_logits(z_prior: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        return (z_prior[src] * z_prior[dst]).sum(dim=1)


# ---------------------------------------------------------------------------
# 4. Pikachu (Paudel & Eberle, ASIACCS 2022 / GIDS-Eval CCS'26)
# ---------------------------------------------------------------------------
class PikachuDynamicWalkGRU(nn.Module):
    """2-hop random-walk structural context embeddings + GRU autoencoder + link prediction."""

    def __init__(self, n_hosts: int, node_in: int = 4, emb_dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.host_emb = nn.Embedding(n_hosts, emb_dim)
        nn.init.normal_(self.host_emb.weight, mean=0.0, std=0.1)
        walk_dim = (node_in + emb_dim) * 3  # [0-hop, 1-hop RW, 2-hop RW]
        self.walk_proj = nn.Linear(walk_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.ae_dec = nn.Linear(hidden, hidden)
        self.hidden = hidden

    def walk_embed(self, rw_adj: torch.Tensor, node_feat: torch.Tensor) -> torch.Tensor:
        x0 = torch.cat([node_feat, self.host_emb.weight], dim=1)
        x1 = torch.sparse.mm(rw_adj, x0)
        x2 = torch.sparse.mm(rw_adj, x1)
        return F.relu(self.walk_proj(torch.cat([x0, x1, x2], dim=1)))

    def step(self, rw_adj: torch.Tensor, node_feat: torch.Tensor, prev_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = F.layer_norm(self.walk_embed(rw_adj, node_feat), (self.hidden,))
        next_h = self.gru(w, prev_h)
        recon_loss = F.mse_loss(self.ae_dec(next_h), w.detach())
        return next_h, recon_loss

    @staticmethod
    def edge_logits(h_state: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        return (h_state[src] * h_state[dst]).sum(dim=1)


# ---------------------------------------------------------------------------
# 5. Anomal-E (Caville et al., IEEE TIFS 2022 / GIDS-Eval CCS'26)
# ---------------------------------------------------------------------------
class AnomalEDGIEncoder(nn.Module):
    """Static edge-aware GraphSAGE + Deep Graph Infomax (DGI) self-supervised contrastive encoder."""

    def __init__(self, in_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.sage1_self = nn.Linear(in_dim, hidden)
        self.sage1_neigh = nn.Linear(in_dim, hidden)
        self.sage2_self = nn.Linear(hidden, hidden)
        self.sage2_neigh = nn.Linear(hidden, hidden)
        self.dgi_bilinear = nn.Bilinear(hidden, hidden, 1)
        self.hidden = hidden

    def encode(self, rw_adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.sage1_self(x) + self.sage1_neigh(torch.sparse.mm(rw_adj, x)))
        h2 = F.relu(self.sage2_self(h1) + self.sage2_neigh(torch.sparse.mm(rw_adj, h1)))
        return h2

    def dgi_loss(self, rw_adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h_pos = self.encode(rw_adj, x)
        perm = torch.randperm(x.size(0))
        h_neg = self.encode(rw_adj, x[perm])
        summary = torch.sigmoid(h_pos.mean(dim=0, keepdim=True)).expand_as(h_pos)
        l_pos = self.dgi_bilinear(h_pos, summary).squeeze(-1)
        l_neg = self.dgi_bilinear(h_neg, summary).squeeze(-1)
        return F.binary_cross_entropy_with_logits(l_pos, torch.ones_like(l_pos)) + F.binary_cross_entropy_with_logits(
            l_neg, torch.zeros_like(l_neg)
        )


# ---------------------------------------------------------------------------
# Training + 58-Day Streaming Evaluation Driver
# ---------------------------------------------------------------------------
def _sample_neg_edges(
    pos_sh: np.ndarray,
    pos_dh: np.ndarray,
    n_hosts: int,
    rng: np.random.RandomState,
    cap: int = 32_768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(pos_sh)
    if n > cap:
        sel = rng.choice(n, size=cap, replace=False)
        p_sh, p_dh = pos_sh[sel], pos_dh[sel]
    else:
        p_sh, p_dh = pos_sh, pos_dh
    half = len(p_sh) // 2
    n_sh = np.concatenate([p_sh[:half], rng.randint(0, n_hosts, size=len(p_sh) - half)])
    n_dh = rng.randint(0, n_hosts, size=len(p_sh))
    return p_sh, p_dh, n_sh, n_dh


def run_lanl_graph_baselines(
    work_dir: Path,
    out_dir: Path,
    *,
    max_days: int | None = None,
    epochs: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = json.loads((work_dir / "lanl_vocab.json").read_text(encoding="utf-8"))
    users = vocab["users"]
    n_users = len(users)
    n_hosts = len(vocab["hosts"])
    auth_types = vocab["auth_types"]
    ntlm_id = auth_types.index("NTLM") if "NTLM" in auth_types else -1
    kerb_id = auth_types.index("Kerberos") if "Kerberos" in auth_types else -1

    day_files = sorted((work_dir / "days").glob("day_*.parquet"))
    if max_days is not None:
        day_files = day_files[:max_days]
    assert day_files, f"No day_*.parquet found under {work_dir / 'days'}"

    # Load Day 0 and Day 1 (0..48h) for Train (0..35h) and Val (35..41.91h)
    init_df = pd.concat([pq.read_table(p).to_pandas() for p in day_files[:2]], ignore_index=True)
    train_df = init_df[init_df["time"] < DEFAULT_TRAIN_END_SEC].reset_index(drop=True)
    val_df = init_df[(init_df["time"] >= DEFAULT_TRAIN_END_SEC) & (init_df["time"] < DEFAULT_VAL_END_SEC)].reset_index(drop=True)
    assert int(train_df["is_redteam"].sum()) == 0
    assert int(val_df["is_redteam"].sum()) == 0

    seen_in_train = np.zeros(n_users, dtype=bool)
    seen_in_train[train_df["src_user_id"].to_numpy(dtype=np.int64)] = True
    train_cohort_frame = pd.DataFrame(
        {
            "subject_id": [users[i] for i in train_df["src_user_id"].to_numpy()],
            "host_id": train_df["dst_host_id"].astype(str),
            "hour_of_day": (train_df["time"].to_numpy() % SECONDS_PER_DAY) // 3600,
        }
    )
    inferrer = OperationalCohortInferrer(map_to_role_tiers=True, seed=seed).fit(train_cohort_frame)
    all_cohorts_str = inferrer.transform_subjects(np.asarray(users, dtype=str))
    priv_user_mask = all_cohorts_str == RoleTier.IT_ADMIN.value

    # Build hourly snapshots strictly on Train (0..34)
    train_df["hour_bin"] = train_df["time"] // 3600
    tr_hours = sorted(train_df["hour_bin"].unique().tolist())
    tr_snaps: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]] = []
    for hb in tr_hours:
        sub = train_df[train_df["hour_bin"] == hb]
        u_sh, u_dh, e_attr, n_feat = build_hour_snapshot(sub, n_hosts, ntlm_id, kerb_id)
        adj = build_normalized_adj(u_sh, u_dh, n_hosts, row_norm=False)
        rw_adj = build_normalized_adj(u_sh, u_dh, n_hosts, row_norm=True)
        ne_t = torch.from_numpy(_aggregate_incident_edges(u_sh, u_dh, e_attr, n_hosts))
        tr_snaps.append((adj, rw_adj, torch.from_numpy(n_feat), ne_t, u_sh, u_dh, e_attr))
    print(f"[lanl-gnn] Built {len(tr_snaps)} Train hourly snapshots (n_hosts={n_hosts:,}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1) Train Euler (NDSS'22)
    euler = EulerDynamicGNN(n_hosts, hidden=32)
    opt_e = torch.optim.Adam(euler.parameters(), lr=1e-2, weight_decay=1e-5)
    t_m = time.perf_counter()
    euler.train()
    for ep in range(epochs):
        h_s = torch.zeros((n_hosts, euler.hidden), dtype=torch.float32)
        tot_l, steps = 0.0, 0
        for s_idx, (adj, _rw, nf, _ne, u_sh, u_dh, _ea) in enumerate(tr_snaps):
            if s_idx > 0 and len(u_sh) > 0:
                p_sh, p_dh, n_sh, n_dh = _sample_neg_edges(u_sh, u_dh, n_hosts, rng)
                pos_l = euler.edge_logits(h_s, torch.from_numpy(p_sh), torch.from_numpy(p_dh))
                neg_l = euler.edge_logits(h_s, torch.from_numpy(n_sh), torch.from_numpy(n_dh))
                loss = F.binary_cross_entropy_with_logits(pos_l, torch.ones_like(pos_l)) + F.binary_cross_entropy_with_logits(
                    neg_l, torch.zeros_like(neg_l)
                )
                opt_e.zero_grad()
                loss.backward()
                opt_e.step()
                tot_l += float(loss.item())
                steps += 1
            h_s = euler.step(adj, nf, h_s.detach())
        if (ep + 1) in (1, epochs):
            print(f"  [Euler] epoch {ep+1:2d}/{epochs} | loss={tot_l/max(steps,1):.4f} | {time.perf_counter()-t_m:.1f}s", flush=True)
    euler.eval()

    # 2) Train ARGUS-Auth (IEEE S&P'24)
    argus = ARGUSAuthDynamicGNN(n_hosts, hidden=32)
    opt_a = torch.optim.Adam(argus.parameters(), lr=8e-3, weight_decay=1e-5)
    t_m = time.perf_counter()
    argus.train()
    for ep in range(epochs):
        h_s = torch.zeros((n_hosts, argus.hidden), dtype=torch.float32)
        tot_l, steps = 0.0, 0
        for s_idx, (adj, _rw, nf, ne_t, u_sh, u_dh, e_attr) in enumerate(tr_snaps):
            if s_idx > 0 and len(u_sh) > 0:
                n = len(u_sh)
                cap = min(n, 32_768)
                sel = rng.choice(n, size=cap, replace=False) if n > cap else np.arange(n)
                p_sh, p_dh, p_ea = u_sh[sel], u_dh[sel], e_attr[sel]
                half = len(p_sh) // 2
                n_sh = np.concatenate([p_sh[:half], rng.randint(0, n_hosts, size=len(p_sh) - half)])
                n_dh = rng.randint(0, n_hosts, size=len(p_sh))
                n_ea = p_ea[rng.permutation(len(p_ea))]
                pos_l = argus.edge_logits(h_s, torch.from_numpy(p_sh), torch.from_numpy(p_dh), torch.from_numpy(p_ea))
                neg_l = argus.edge_logits(h_s, torch.from_numpy(n_sh), torch.from_numpy(n_dh), torch.from_numpy(n_ea))
                p_pr, n_pr = torch.sigmoid(pos_l), torch.sigmoid(neg_l)
                loss = (
                    ((1.0 - p_pr) ** 2 * F.binary_cross_entropy_with_logits(pos_l, torch.ones_like(pos_l), reduction="none")).mean()
                    + (n_pr**2 * F.binary_cross_entropy_with_logits(neg_l, torch.zeros_like(neg_l), reduction="none")).mean()
                )
                opt_a.zero_grad()
                loss.backward()
                opt_a.step()
                tot_l += float(loss.item())
                steps += 1
            h_s = argus.step(adj, nf, ne_t, h_s.detach())
        if (ep + 1) in (1, epochs):
            print(f"  [ARGUS-Auth] epoch {ep+1:2d}/{epochs} | loss={tot_l/max(steps,1):.4f} | {time.perf_counter()-t_m:.1f}s", flush=True)
    argus.eval()

    # 3) Train VGRNN (NeurIPS'19 / GIDS-Eval CCS'26)
    vgrnn = VGRNNDynamic(n_hosts, hidden=32, z_dim=16)
    opt_v = torch.optim.Adam(vgrnn.parameters(), lr=1e-2, weight_decay=1e-5)
    t_m = time.perf_counter()
    vgrnn.train()
    for ep in range(epochs):
        h_s = torch.zeros((n_hosts, vgrnn.hidden), dtype=torch.float32)
        tot_l, steps = 0.0, 0
        for s_idx, (adj, _rw, nf, _ne, u_sh, u_dh, _ea) in enumerate(tr_snaps):
            next_h, p_mu, kl = vgrnn.forward_step(adj, nf, h_s.detach(), sample=True)
            if s_idx > 0 and len(u_sh) > 0:
                p_sh, p_dh, n_sh, n_dh = _sample_neg_edges(u_sh, u_dh, n_hosts, rng)
                pos_l = vgrnn.edge_logits(p_mu, torch.from_numpy(p_sh), torch.from_numpy(p_dh))
                neg_l = vgrnn.edge_logits(p_mu, torch.from_numpy(n_sh), torch.from_numpy(n_dh))
                loss = (
                    F.binary_cross_entropy_with_logits(pos_l, torch.ones_like(pos_l))
                    + F.binary_cross_entropy_with_logits(neg_l, torch.zeros_like(neg_l))
                    + 0.1 * kl
                )
                opt_v.zero_grad()
                loss.backward()
                opt_v.step()
                tot_l += float(loss.item())
                steps += 1
            h_s = next_h.detach()
        if (ep + 1) in (1, epochs):
            print(f"  [VGRNN] epoch {ep+1:2d}/{epochs} | loss={tot_l/max(steps,1):.4f} | {time.perf_counter()-t_m:.1f}s", flush=True)
    vgrnn.eval()

    # 4) Train Pikachu (ASIACCS'22 / GIDS-Eval CCS'26)
    pikachu = PikachuDynamicWalkGRU(n_hosts, hidden=32)
    opt_p = torch.optim.Adam(pikachu.parameters(), lr=1e-2, weight_decay=1e-5)
    t_m = time.perf_counter()
    pikachu.train()
    for ep in range(epochs):
        h_s = torch.zeros((n_hosts, pikachu.hidden), dtype=torch.float32)
        prev_rec = torch.tensor(0.0)
        tot_l, steps = 0.0, 0
        for s_idx, (_adj, rw_adj, nf, _ne, u_sh, u_dh, _ea) in enumerate(tr_snaps):
            if s_idx > 0 and len(u_sh) > 0:
                p_sh, p_dh, n_sh, n_dh = _sample_neg_edges(u_sh, u_dh, n_hosts, rng)
                pos_l = pikachu.edge_logits(h_s, torch.from_numpy(p_sh), torch.from_numpy(p_dh))
                neg_l = pikachu.edge_logits(h_s, torch.from_numpy(n_sh), torch.from_numpy(n_dh))
                loss = (
                    F.binary_cross_entropy_with_logits(pos_l, torch.ones_like(pos_l))
                    + F.binary_cross_entropy_with_logits(neg_l, torch.zeros_like(neg_l))
                    + 0.05 * prev_rec
                )
                opt_p.zero_grad()
                loss.backward()
                opt_p.step()
                tot_l += float(loss.item())
                steps += 1
            h_s, prev_rec = pikachu.step(rw_adj, nf, h_s.detach())
        if (ep + 1) in (1, epochs):
            print(f"  [Pikachu] epoch {ep+1:2d}/{epochs} | loss={tot_l/max(steps,1):.4f} | {time.perf_counter()-t_m:.1f}s", flush=True)
    pikachu.eval()

    # 5) Train Anomal-E (IEEE TIFS'22 / GIDS-Eval CCS'26): Static GraphSAGE + DGI + IsolationForest
    t_m = time.perf_counter()
    st_sh, st_dh, st_ea, st_nf = build_hour_snapshot(train_df, n_hosts, ntlm_id, kerb_id)
    st_rw_adj = build_normalized_adj(st_sh, st_dh, n_hosts, row_norm=True)
    st_ne = _aggregate_incident_edges(st_sh, st_dh, st_ea, n_hosts)
    st_x = torch.from_numpy(np.column_stack([st_nf, st_ne]).astype(np.float32))
    anomale = AnomalEDGIEncoder(in_dim=st_x.shape[1], hidden=16)
    opt_dgi = torch.optim.Adam(anomale.parameters(), lr=1e-2)
    anomale.train()
    for _ in range(max(epochs * 2, 16)):
        loss = anomale.dgi_loss(st_rw_adj, st_x)
        opt_dgi.zero_grad()
        loss.backward()
        opt_dgi.step()
    anomale.eval()
    with torch.no_grad():
        anomale_h = anomale.encode(st_rw_adj, st_x).numpy().astype(np.float32)  # (n_hosts, 16)
    ae_cap = min(len(st_sh), 65_536)
    ae_sel = rng.choice(len(st_sh), size=ae_cap, replace=False) if len(st_sh) > ae_cap else np.arange(len(st_sh))
    ae_tr_feat = np.column_stack([anomale_h[st_sh[ae_sel]], anomale_h[st_dh[ae_sel]], st_ea[ae_sel]])
    anomale_if = IsolationForest(n_estimators=64, max_samples=min(8192, len(ae_tr_feat)), random_state=seed, n_jobs=_if_jobs()).fit(ae_tr_feat)
    print(f"  [Anomal-E] DGI + IF fitted on {len(st_sh):,} static Train edges in {time.perf_counter()-t_m:.1f}s", flush=True)

    # Roll all 4 dynamic encoders causally through Train snapshots to obtain end-of-Train hidden states
    with torch.no_grad():
        h_euler = torch.zeros((n_hosts, euler.hidden), dtype=torch.float32)
        h_argus = torch.zeros((n_hosts, argus.hidden), dtype=torch.float32)
        h_vgrnn = torch.zeros((n_hosts, vgrnn.hidden), dtype=torch.float32)
        h_pika = torch.zeros((n_hosts, pikachu.hidden), dtype=torch.float32)
        for adj, rw_adj, nf, ne_t, _sh, _dh, _ea in tr_snaps:
            h_euler = euler.step(adj, nf, h_euler)
            h_argus = argus.step(adj, nf, ne_t, h_argus)
            h_vgrnn, _, _ = vgrnn.forward_step(adj, nf, h_vgrnn, sample=False)
            h_pika, _ = pikachu.step(rw_adj, nf, h_pika)

    def _score_and_advance_frame(df_chunk: pd.DataFrame) -> dict[str, np.ndarray]:
        nonlocal h_euler, h_argus, h_vgrnn, h_pika
        n = len(df_chunk)
        out = {
            "euler_ndss22": np.empty(n, dtype=np.float64),
            "argus_auth_sp24": np.empty(n, dtype=np.float64),
            "vgrnn_neurips19": np.empty(n, dtype=np.float64),
            "pikachu_asiaccs22": np.empty(n, dtype=np.float64),
            "anomal_e_tifs22": np.empty(n, dtype=np.float64),
        }
        hr_bins = df_chunk["time"].to_numpy(dtype=np.int64) // 3600
        uniq_hrs = np.unique(hr_bins)
        with torch.no_grad():
            for hb in uniq_hrs:
                mask = hr_bins == hb
                sub = df_chunk.loc[mask]
                u_sh, u_dh, e_attr, n_feat = build_hour_snapshot(sub, n_hosts, ntlm_id, kerb_id)
                if len(u_sh) == 0:
                    continue
                t_sh = torch.from_numpy(u_sh)
                t_dh = torch.from_numpy(u_dh)
                t_ea = torch.from_numpy(e_attr)

                # Score strictly using H_{h-1} (ZERO future leakage!)
                e_edge = (1.0 - torch.sigmoid(euler.edge_logits(h_euler, t_sh, t_dh))).numpy().astype(np.float64)
                a_edge = (1.0 - torch.sigmoid(argus.edge_logits(h_argus, t_sh, t_dh, t_ea))).numpy().astype(np.float64)
                v_mu, _ = vgrnn.prior_params(h_vgrnn)
                v_edge = (1.0 - torch.sigmoid(vgrnn.edge_logits(v_mu, t_sh, t_dh))).numpy().astype(np.float64)
                p_edge = (1.0 - torch.sigmoid(pikachu.edge_logits(h_pika, t_sh, t_dh))).numpy().astype(np.float64)
                ae_feat = np.column_stack([anomale_h[u_sh], anomale_h[u_dh], e_attr])
                d_edge = (-anomale_if.score_samples(ae_feat)).astype(np.float64)

                # Back-project unique snapshot edge scores to every event in this hour
                ev_keys = (sub["src_host_id"].to_numpy(dtype=np.int64) << 24) | sub["dst_host_id"].to_numpy(dtype=np.int64)
                edge_keys = (u_sh << 24) | u_dh
                pos = np.searchsorted(edge_keys, ev_keys)
                out["euler_ndss22"][mask] = e_edge[pos]
                out["argus_auth_sp24"][mask] = a_edge[pos]
                out["vgrnn_neurips19"][mask] = v_edge[pos]
                out["pikachu_asiaccs22"][mask] = p_edge[pos]
                out["anomal_e_tifs22"][mask] = d_edge[pos]

                # Advance causal hidden states AFTER scoring hour `hb`
                adj = build_normalized_adj(u_sh, u_dh, n_hosts, row_norm=False)
                rw_adj = build_normalized_adj(u_sh, u_dh, n_hosts, row_norm=True)
                nf_t = torch.from_numpy(n_feat)
                ne_t = torch.from_numpy(_aggregate_incident_edges(u_sh, u_dh, e_attr, n_hosts))
                h_euler = euler.step(adj, nf_t, h_euler)
                h_argus = argus.step(adj, nf_t, ne_t, h_argus)
                h_vgrnn, _, _ = vgrnn.forward_step(adj, nf_t, h_vgrnn, sample=False)
                h_pika, _ = pikachu.step(rw_adj, nf_t, h_pika)
        return out

    # Calibrate Val thresholds strictly on Val (35..41.91h)
    val_scores = _score_and_advance_frame(val_df)
    collectors: dict[str, StreamingRankCollector] = {}
    for name, vs in val_scores.items():
        lo = float(np.quantile(vs, 0.0001)) - 0.1
        hi = float(np.quantile(vs, 0.9999)) + 0.5
        collectors[name] = StreamingRankCollector(
            name=name,
            val_thr_1pct=float(np.quantile(vs, 0.99)),
            val_thr_01pct=float(np.quantile(vs, 0.999)),
            hist_lo=lo,
            hist_hi=max(hi, lo + 1.0),
        )

    del init_df, train_df, val_df, tr_snaps
    gc.collect()

    # Stream through all Test days (t >= 150,885s -> Day 58)
    for day_path in day_files:
        day_idx = int(day_path.stem.split("_")[-1])
        df_day = pq.read_table(day_path).to_pandas()
        df_day = df_day[df_day["time"] >= DEFAULT_VAL_END_SEC].reset_index(drop=True)
        if df_day.empty:
            continue
        sc_map = _score_and_advance_frame(df_day)
        y = df_day["is_redteam"].to_numpy(dtype=bool)
        ts = df_day["time"].to_numpy(dtype=np.int64)
        su = df_day["src_user_id"].to_numpy(dtype=np.int64)
        sh = df_day["src_host_id"].to_numpy(dtype=np.int64)
        dh = df_day["dst_host_id"].to_numpy(dtype=np.int64)
        seen_m = seen_in_train[su]
        priv_m = priv_user_mask[su]
        for name, sc in sc_map.items():
            collectors[name].update(sc, y, ts, su, sh, dh, seen_m, priv_m, day_idx=day_idx)
        if day_idx % 10 == 0 or day_idx == len(day_files) - 1:
            print(f"[lanl-gnn] day {day_idx:02d} done | rows={len(df_day):,} | rt={int(y.sum())} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)

    results = {name: col.finalize() for name, col in collectors.items()}
    report = {
        "protocol": "LMDEval / AuthBench / GIDS-Eval Fair Unfiltered 58d (All 5 GIDS-Eval Graph Systems)",
        "days_evaluated": len(day_files),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "methods": results,
    }
    (out_dir / "lanl2015_graph_baselines.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Emit merged 12-model comparison Markdown table if `lanl2015_results_auth_only.json` exists
    merged_methods: dict[str, Any] = {}
    base_json = out_dir / "lanl2015_results_auth_only.json"
    if base_json.exists():
        merged_methods.update(json.loads(base_json.read_text(encoding="utf-8")).get("methods", {}))
    merged_methods.update(results)

    lines = [
        f"# LANL 2015 Fair Unfiltered Full Comparison ({len(day_files)} days, AuthBench + All 6 GIDS-Eval Systems + RCAD)",
        "",
        "| Method | ROC-AUC | PR (dup=yes) | PR (dup=no) | R@10 apd | R@50 apd | R@100 apd | R@500 apd | 1st-Hit apd | TTFD@100 (h) | Unseen FPR | Priv FPR | Day31-58 FP/d@0.1% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in merged_methods.items():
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
    (out_dir / "lanl2015_full_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[lanl-gnn] ALL DONE in {report['elapsed_seconds']}s -> {out_dir / 'lanl2015_full_comparison.md'}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run all 5 GIDS-Eval graph baselines on LANL 2015 fair unfiltered protocol.")
    p.add_argument("--work-dir", type=Path, default=Path("data/processed_lanl"))
    p.add_argument("--out", type=Path, default=Path("outputs/paper_rcad_lanl_full58"))
    p.add_argument("--max-days", type=int, default=None)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_lanl_graph_baselines(args.work_dir, args.out, max_days=args.max_days, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
