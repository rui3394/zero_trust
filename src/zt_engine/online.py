"""Single-request online path: every channel -> hard gates -> fusion -> SA-ZT, with no pandas on the hot path.

Every request is scored by the same model code as the batch evaluation (`score_columns` receives
one-element arrays, and M3 runs exact O(W) incremental 2-layer causal graph aggregation + one GRU
cell step from cached Layer-1 buffers), so `OnlineScorer.submit` and `TrustPipeline.score` agree
up to floating-point accumulation (`< 1e-6`) while avoiding full-window recomputation. M3's
empirical-Bayes shrinkage and the second-order joint channel go through the very same vectorized
functions as the batch path, applied to one row.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from zt_engine.data.splits import (
    DOMINANT_SHARE,
    HOST_CLASS_OTHER_DEDICATED,
    HOST_CLASS_OWN,
    HOST_CLASS_SHARED,
    HOST_CLASS_SUP,
    HOST_CLASS_UNKNOWN,
    HOST_MIN_EVENTS,
    HOST_TRAILING_WINDOW,
    OFF_HOURS_END,
    OFF_HOURS_START,
    STRANGER_SHARE,
)
from zt_engine.engine.fusion import EXTENDED_MODEL_ORDER, FusedTrustResult
from zt_engine.engine.gates import hard_gate_for_row
from zt_engine.engine.policy_sazt import SAZTPolicyEngine
from zt_engine.engine.session_risk import timestamp_to_seconds
from zt_engine.models.features import ROLE_INDEX
from zt_engine.models.m3_behavior import DEVIATION_WEIGHT, UNSEEN_ACTION_CONFIDENCE

MODEL_NAMES: tuple[str, ...] = ("m1_identity", "m2_device", "m3_behavior", "m4_permission", "m5_context")
EXTENDED_MODEL_NAMES: tuple[str, ...] = EXTENDED_MODEL_ORDER  # + the second-order joint channel


def _bce_scalar(z: float, target: bool) -> float:
    """Numerically stable scalar binary cross-entropy with logits."""
    softplus = z + math.log1p(math.exp(-z)) if z > 0.0 else math.log1p(math.exp(z))
    return softplus - (z if target else 0.0)


class _RingTensor:
    """Contiguous 2x-capacity ring buffer returning zero-copy trailing views in amortized O(1)."""

    __slots__ = ("cap", "buf", "pos")

    def __init__(self, cap: int, width: int, *, dtype: torch.dtype, device: torch.device) -> None:
        self.cap = cap
        shape = (2 * cap, width) if width > 0 else (2 * cap,)
        self.buf = torch.empty(shape, dtype=dtype, device=device)
        self.pos = 0

    def append_and_view(self, item: torch.Tensor) -> torch.Tensor:
        if self.pos == 2 * self.cap:
            self.buf[: self.cap].copy_(self.buf[self.cap :])
            self.pos = self.cap
        self.buf[self.pos] = item
        self.pos += 1
        start = self.pos - self.cap if self.pos > self.cap else 0
        return self.buf[start : self.pos]

    def rollback_one(self) -> None:
        if self.pos > 0:
            self.pos -= 1


class _SubjectState:
    """Incremental per-subject M3 cache supporting `dual_gcn_gru`, `plain_gru`, and `causal_transformer`."""

    __slots__ = ("e1", "e2", "hosts", "assets", "i1", "i2", "keys", "codes", "k_rings", "v_rings", "hidden", "depth")

    def __init__(
        self,
        backbone: str,
        near: int,
        far: int,
        gcn_dim: int,
        key_dim: int,
        hidden_dim: int,
        n_layers: int,
        device: torch.device,
    ) -> None:
        self.e1 = _RingTensor(near, gcn_dim, dtype=torch.float32, device=device) if backbone == "dual_gcn_gru" else None
        self.e2 = _RingTensor(near, gcn_dim, dtype=torch.float32, device=device) if backbone == "dual_gcn_gru" else None
        self.hosts = _RingTensor(near, 0, dtype=torch.long, device=device) if backbone == "dual_gcn_gru" else None
        self.assets = _RingTensor(near, 0, dtype=torch.long, device=device) if backbone == "dual_gcn_gru" else None
        self.i1 = _RingTensor(far, gcn_dim, dtype=torch.float32, device=device) if backbone == "dual_gcn_gru" else None
        self.i2 = _RingTensor(far, gcn_dim, dtype=torch.float32, device=device) if backbone == "dual_gcn_gru" else None
        self.keys = _RingTensor(far, key_dim, dtype=torch.float32, device=device) if backbone == "dual_gcn_gru" else None
        self.codes: dict[str, int] = {}
        self.k_rings = (
            [_RingTensor(near, hidden_dim, dtype=torch.float32, device=device) for _ in range(n_layers)]
            if backbone == "causal_transformer"
            else []
        )
        self.v_rings = (
            [_RingTensor(near, hidden_dim, dtype=torch.float32, device=device) for _ in range(n_layers)]
            if backbone == "causal_transformer"
            else []
        )
        self.hidden = torch.zeros(1, hidden_dim, dtype=torch.float32, device=device)
        self.depth = 0


class IncrementalContextUpdater:
    """Zero-pandas, strictly causal single-event incremental context updater for E2E latency benchmarking.

    Maintains per-user trailing 24h/7d USB counts, 24h cross-host logons, inter-event time gaps,
    LDAP absence streaks, per-host session owners, and per-host trailing 400-event ownership shares
    using train-fitted topology tables only.
    """

    def __init__(
        self,
        owner_pc_map: Mapping[str, str] | None = None,
        host_domain_map: Mapping[str, str] | None = None,
        tree_depth: Mapping[str, int] | None = None,
    ) -> None:
        self.owner_pc_map = dict(owner_pc_map or {})
        self.host_domain_map = dict(host_domain_map or {})
        self.tree_depth = dict(tree_depth or {})
        self._user_last_ts: dict[str, float] = {}
        self._user_usb_ts: dict[str, deque[float]] = {}
        self._user_cross_ts: dict[str, deque[float]] = {}
        self._user_ldap: dict[str, tuple[int, int, bool]] = {}  # (prev_month, prev_streak, prev_active)
        self._host_session: dict[str, str | None] = {}
        self._host_ring: dict[str, deque[str]] = {}
        self._host_win_cnt: dict[str, dict[str, int]] = {}
        self._host_cum_cnt: dict[str, dict[str, int]] = {}
        self._host_total: dict[str, int] = {}

    def reset(self) -> None:
        self._user_last_ts.clear()
        self._user_usb_ts.clear()
        self._user_cross_ts.clear()
        self._user_ldap.clear()
        self._host_session.clear()
        self._host_ring.clear()
        self._host_win_cnt.clear()
        self._host_cum_cnt.clear()
        self._host_total.clear()

    def update(self, raw_event: Mapping[str, Any]) -> dict[str, Any]:
        """Update incremental causal context states with one event and return enriched event dict."""
        event = dict(raw_event)
        ts = event["timestamp"]
        ts_sec = timestamp_to_seconds(ts)
        if hasattr(ts, "hour"):
            hour = int(ts.hour)
            weekday = int(ts.dayofweek if hasattr(ts, "dayofweek") else ts.weekday())
            month_idx = int(ts.year) * 12 + int(ts.month)
        else:
            p = pd.Timestamp(ts)
            hour, weekday, month_idx = int(p.hour), int(p.dayofweek), int(p.year) * 12 + int(p.month)

        subject = str(event.get("subject_id", ""))
        host = str(event.get("host_id", ""))
        sup = str(event.get("subject_supervisor_id", "") or "")
        action = str(event.get("action_canonical", ""))
        ldap_active = bool(event.get("subject_ldap_active", True))
        usb_mounted = bool(event.get("usb_mounted", False))

        # 1) Time gap and calendar features.
        prev_ts = self._user_last_ts.get(subject)
        gap = max(0.0, ts_sec - prev_ts) if prev_ts is not None else 0.0
        self._user_last_ts[subject] = ts_sec
        is_weekend = weekday >= 5
        is_off_hours = (hour < OFF_HOURS_END) or (hour >= OFF_HOURS_START) or is_weekend

        # 2) Causal host relationship & trailing-window ownership shares (strictly past events on host).
        total = self._host_total.get(host, 0)
        win_cnts = self._host_win_cnt.get(host)
        cum_cnts = self._host_cum_cnt.get(host)
        ring = self._host_ring.get(host)
        if win_cnts is None:
            win_cnts, cum_cnts, ring = {}, {}, deque()
            self._host_win_cnt[host] = win_cnts
            self._host_cum_cnt[host] = cum_cnts
            self._host_ring[host] = ring

        win_len = len(ring)
        enough = win_len >= HOST_MIN_EVENTS
        own_share = (win_cnts.get(subject, 0) / win_len) if win_len > 0 else 0.0
        cum_share = (cum_cnts.get(subject, 0) / total) if total > 0 else 0.0
        sup_share = (win_cnts.get(sup, 0) / win_len) if (win_len > 0 and sup) else 0.0
        other_dom = False
        if enough and win_len > 0:
            for u, c in win_cnts.items():
                if u != subject and (c / win_len) >= DOMINANT_SHARE:
                    other_dom = True
                    break

        train_owner = self.owner_pc_map.get(host)
        own = (train_owner == subject) or (enough and own_share >= DOMINANT_SHARE)
        sup_host = (not own) and enough and (sup_share >= DOMINANT_SHARE) and bool(sup)
        other_dedicated = (not own) and (not sup_host) and enough and other_dom and (cum_share < STRANGER_SHARE)
        shared = (not own) and (not sup_host) and enough and (not other_dedicated)
        if own:
            host_class = HOST_CLASS_OWN
        elif sup_host:
            host_class = HOST_CLASS_SUP
        elif other_dedicated:
            host_class = HOST_CLASS_OTHER_DEDICATED
        elif shared:
            host_class = HOST_CLASS_SHARED
        else:
            host_class = HOST_CLASS_UNKNOWN

        # Advance host history after reading strictly-past shares.
        if win_len == HOST_TRAILING_WINDOW:
            evicted = ring.popleft()
            rem = win_cnts[evicted] - 1
            if rem <= 0:
                del win_cnts[evicted]
            else:
                win_cnts[evicted] = rem
        ring.append(subject)
        win_cnts[subject] = win_cnts.get(subject, 0) + 1
        cum_cnts[subject] = cum_cnts.get(subject, 0) + 1
        self._host_total[host] = total + 1

        # 3) Per-host session mismatch.
        cur_owner = self._host_session.get(host)
        session_mismatch = False
        if action == "Logon":
            self._host_session[host] = subject
        elif action == "Logoff":
            if cur_owner == subject:
                self._host_session[host] = None
        elif cur_owner is not None and cur_owner != subject:
            session_mismatch = True

        # 4) Trailing 24h cross-host logon count (strictly past) and 24h/7d USB counts (inclusive of current).
        cross_q = self._user_cross_ts.get(subject)
        if cross_q is None:
            cross_q = deque()
            self._user_cross_ts[subject] = cross_q
        cutoff_24h = ts_sec - 86400.0
        while cross_q and cross_q[0] <= cutoff_24h:
            cross_q.popleft()
        # Strictly earlier timestamps `(t - 24h, t)` matching `splits._causal_recent_cross_host_count`.
        recent_cross_host = sum(1 for t in cross_q if t < ts_sec)
        if action == "Logon" and host_class not in (HOST_CLASS_OWN, HOST_CLASS_UNKNOWN):
            cross_q.append(ts_sec)

        usb_q = self._user_usb_ts.get(subject)
        if usb_q is None:
            usb_q = deque()
            self._user_usb_ts[subject] = usb_q
        if usb_mounted:
            usb_q.append(ts_sec)
        cutoff_7d = ts_sec - 7.0 * 86400.0
        while usb_q and usb_q[0] <= cutoff_7d:
            usb_q.popleft()
        usb_7d = len(usb_q)
        usb_24h = 0
        for t in reversed(usb_q):
            if t > cutoff_24h:
                usb_24h += 1
            else:
                break

        # 5) LDAP absent streak (matches `splits._causal_ldap_absent_streak` exact state transition).
        prev_month, prev_streak, prev_active = self._user_ldap.get(subject, (-1, 0, True))
        if ldap_active:
            streak = 0
        elif month_idx != prev_month and not prev_active:
            streak = prev_streak + 1
        else:
            streak = 1
        self._user_ldap[subject] = (month_idx, streak, ldap_active)

        host_dom = self.host_domain_map.get(host)
        cross_domain = (host_dom != str(event.get("subject_domain", ""))) if host_dom is not None else bool(event.get("cross_domain_flag", False))

        event.update(
            {
                "hour_of_day": hour,
                "is_off_hours": is_off_hours,
                "is_weekend": is_weekend,
                "log_time_gap": math.log1p(gap) / 6.0 if prev_ts is not None else 0.0,
                "host_class": host_class,
                "host_owner_known": host_class != HOST_CLASS_UNKNOWN,
                "is_own_host": own,
                "is_sup_host": sup_host,
                "host_user_cum_share": cum_share,
                "session_user_mismatch": session_mismatch,
                "recent_cross_host_count": recent_cross_host,
                "recent_usb_count_24h": usb_24h,
                "recent_usb_count_7d": usb_7d,
                "ldap_absent_streak": streak,
                "subject_tree_depth": int(self.tree_depth.get(subject, 0)),
                "cross_domain_flag": cross_domain,
            }
        )
        return event


class OnlineScorer:
    """Evaluates one request at a time, causally, from a plain mapping of the event's columns."""

    def __init__(self, pipeline: Any) -> None:
        self.pipe = pipeline
        active = tuple(getattr(pipeline, "active_models", MODEL_NAMES))
        self.m3 = pipeline.models.get("m3_behavior") if "m3_behavior" in active else None
        # The second-order joint channel is scored right after M3, from M3's causal state.
        self.m6 = pipeline.models.get("m6_joint") if "m6_joint" in active else None
        self._names = active
        self.policy: SAZTPolicyEngine = pipeline.policy
        self.states: dict[str, _SubjectState] = {}
        self._session_state: dict[tuple[str, str], Any] = {}
        self.calls = 0

        # Precompute immutable eval-time M3 constants once to keep the per-request hot path minimal.
        self._backbone = "none"
        self._n_layers = 0
        if self.m3 is not None:
            net = self.m3.net
            net.eval()
            self._backbone = str(getattr(self.m3, "backbone", "dual_gcn_gru"))
            self._device = self.m3.device
            self._near = int(net.explicit_window)
            self._far = int(net.implicit_window)
            self._gcn_dim = int(net.explicit_1.out_features) if self._backbone == "dual_gcn_gru" else 0
            self._key_dim = int(net.key.out_features) if self._backbone == "dual_gcn_gru" else 0
            self._n_layers = len(net.blocks) if self._backbone == "causal_transformer" else 0
            self._inv_sqrt_k = (1.0 / math.sqrt(self._key_dim)) if self._key_dim > 0 else 1.0
            with torch.inference_mode():
                if self._backbone == "dual_gcn_gru":
                    decay_val = float(F.softplus(net.decay))
                    self._decay_offsets = decay_val * torch.arange(
                        self._far - 1, -1, -1, dtype=torch.float32, device=self._device
                    )
                else:
                    self._decay_offsets = None
                self._prototypes = F.normalize(net.prototypes, dim=-1)
                init_logits = net.initial_logits(1)
                self._init_logits = {name: head[0, 0] for name, head in init_logits.items()}
            self._cat_buf = torch.empty((6,), dtype=torch.long, device=self._device)
            self._num_buf = torch.empty((8,), dtype=torch.float32, device=self._device)

    def reset(self) -> None:
        self.states.clear()
        self._session_state.clear()
        self.calls = 0

    # ------------------------------------------------------------------ M3 incremental state
    def _m3(self, subject: str, row: Mapping[str, Any], *, learn: bool = True) -> dict[str, Any]:
        m3, spec, net = self.m3, self.m3.spec, self.m3.net
        role_str = str(row.get("subject_role_tier", ""))
        action = spec.action_index.get(str(row.get("action_canonical", "")))
        role_idx = ROLE_INDEX.get(role_str, 0)
        host_cls = int(row.get("host_class", 0) or 0)
        sens_raw = row.get("asset_sensitivity", 3)
        sens_val = 0 if (sens_raw is None or (isinstance(sens_raw, float) and math.isnan(sens_raw))) else int(sens_raw)
        sens_cat = min(max(sens_val, 0), 3)
        sens_target = min(max(sens_val if sens_val > 0 else 3, 1), 3) - 1
        exfil = bool(row.get("exfil_channel_flag", False))
        off_hours = bool(row.get("is_off_hours", False))

        self._cat_buf[0] = role_idx
        self._cat_buf[1] = spec.domain_index.get(str(row.get("subject_domain", "")), 0)
        self._cat_buf[2] = 0 if action is None else action + 1
        self._cat_buf[3] = sens_cat
        self._cat_buf[4] = host_cls + 1
        self._cat_buf[5] = spec.asset_cluster_index.get(str(row.get("asset_id", "")), 0)

        hour = float(row.get("hour_of_day", 12))
        angle = 2.0 * math.pi * hour / 24.0
        self._num_buf[0] = math.sin(angle)
        self._num_buf[1] = math.cos(angle)
        self._num_buf[2] = float(off_hours)
        self._num_buf[3] = float(bool(row.get("is_weekend", False)))
        self._num_buf[4] = float(exfil)
        self._num_buf[5] = float(bool(row.get("cross_domain_flag", False)))
        self._num_buf[6] = float(row.get("log_time_gap", 0.0) or 0.0)
        self._num_buf[7] = math.log1p(float(row.get("recent_cross_host_count", 0) or 0.0)) / 3.0

        state = self.states.get(subject)
        if state is None:
            state = _SubjectState(
                self._backbone,
                self._near,
                self._far,
                self._gcn_dim,
                self._key_dim,
                m3.hidden_dim,
                self._n_layers,
                self._device,
            )
            if learn:
                self.states[subject] = state

        h_key = f"h:{row.get('host_id', '')}"
        a_key = f"a:{row.get('asset_id', '')}"
        host_code = state.codes.setdefault(h_key, len(state.codes)) if learn else state.codes.get(h_key, -2)
        asset_code = state.codes.setdefault(a_key, len(state.codes)) if learn else state.codes.get(a_key, -2)

        with torch.inference_mode():
            x = net.embed(self._cat_buf, self._num_buf)  # (hidden_dim,)

            # Decode strictly from the state *before* absorbing this event.
            if state.depth == 0:
                logits = self._init_logits
            elif self._backbone == "causal_transformer":
                dec = net.decode(state.hidden)
                logits = {name: head[0] for name, head in dec.items()}
            else:
                dec = net.decode(net.bi_proj(state.hidden))
                logits = {name: head[0] for name, head in dec.items()}

            if self._backbone == "dual_gcn_gru":
                e1_in_t = net.explicit_1(x)
                i1_in_t = net.implicit_1(x)
                q_t = net.query(x)
                k_t = net.key(x)

                e1_win = state.e1.append_and_view(e1_in_t)
                h_win = state.hosts.append_and_view(torch.tensor(host_code, dtype=torch.long, device=self._device))
                a_win = state.assets.append_and_view(torch.tensor(asset_code, dtype=torch.long, device=self._device))
                m = e1_win.shape[0]
                w_exp = torch.ones(m, dtype=torch.float32, device=self._device)
                if m > 1:
                    if host_code >= 0:
                        w_exp[:-1] += 0.5 * (h_win[:-1] == host_code).to(torch.float32)
                    if asset_code >= 0:
                        w_exp[:-1] += 0.5 * (a_win[:-1] == asset_code).to(torch.float32)
                w_exp = w_exp / w_exp.sum().clamp_min(1e-6)
                exp_l1 = F.relu(torch.mv(e1_win.t(), w_exp))
                e2_win = state.e2.append_and_view(net.explicit_2(exp_l1))
                exp_l2 = F.relu(torch.mv(e2_win.t(), w_exp))

                i1_win = state.i1.append_and_view(i1_in_t)
                k_win = state.keys.append_and_view(k_t)
                p = i1_win.shape[0]
                attn_logits = torch.mv(k_win, q_t) * self._inv_sqrt_k - self._decay_offsets[self._far - p :]
                attn = torch.softmax(attn_logits, dim=-1)
                imp_l1 = F.relu(torch.mv(i1_win.t(), attn))
                i2_win = state.i2.append_and_view(net.implicit_2(imp_l1))
                imp_l2 = F.relu(torch.mv(i2_win.t(), attn))

                gate = torch.sigmoid(net.fuse_gate(torch.cat((exp_l2, imp_l2), dim=-1)))
                node = net.norm(gate * exp_l2 + (1.0 - gate) * imp_l2)
                next_hidden = net.gru_step(state.hidden, node)
                vector = F.normalize(net.bi_proj(next_hidden)[0], dim=-1)
            elif self._backbone == "plain_gru":
                next_hidden = net.gru_step(state.hidden, x)
                vector = F.normalize(net.bi_proj(next_hidden)[0], dim=-1)
            else:  # causal_transformer
                h_cur = x
                for blk, kr, vr in zip(net.blocks, state.k_rings, state.v_rings):
                    h_cur = blk.step(h_cur, kr, vr)
                st_cur = net.final_norm(h_cur)
                next_hidden = st_cur.unsqueeze(0)
                vector = F.normalize(st_cur, dim=-1)

            dev = float(1.0 - torch.dot(vector, self._prototypes[role_idx]))

            act_nll = 0.0 if action is None else float(-F.log_softmax(logits["action"], dim=-1)[action])
            host_nll = float(-F.log_softmax(logits["host_class"], dim=-1)[min(max(host_cls, 0), 4)])
            sens_nll = float(-F.log_softmax(logits["asset_sensitivity"], dim=-1)[sens_target])
            bin_logits = logits["binary"]
            exfil_nll = _bce_scalar(float(bin_logits[0]), exfil)
            off_nll = _bce_scalar(float(bin_logits[1]), off_hours)

        depth = state.depth
        if learn:
            state.hidden = next_hidden
            state.depth = depth + 1
        else:
            if self._backbone == "dual_gcn_gru":
                for ring in (state.e1, state.e2, state.hosts, state.assets, state.i1, state.i2, state.keys):
                    ring.rollback_one()
            elif self._backbone == "causal_transformer":
                for ring in (*state.k_rings, *state.v_rings):
                    ring.rollback_one()

        nll = np.array([act_nll, host_nll, sens_nll, exfil_nll, off_nll], dtype=np.float64)
        self.last = {"nll": nll, "dev": dev, "depth": depth, "unseen": action is None}
        # Same vectorized formula as the batch scorer (`risk_terms`), on one row: role ratios or,
        # for a profiled user, the Z-space empirical-Bayes shrinkage toward the user's reference.
        state_vec = vector.float().cpu().numpy()  # (hidden_dim,) float32, L2-normalized, causal
        risk, dev_ratio = m3.risk_terms(
            nll[None, :], np.array([dev]), state_vec[None, :], np.array([action is None]),
            np.array([role_str], dtype=object), np.array([subject], dtype=object),
        )
        trust = math.exp(-(0.9 * float(risk[0]) + DEVIATION_WEIGHT * max(float(dev_ratio[0]), 0.0)))
        confidence = min(1.0, max(0.0, 0.3 + 0.7 * math.sqrt(depth / 10.0)))
        if action is None:
            confidence *= UNSEEN_ACTION_CONFIDENCE
        return {
            "trust": trust, "confidence": confidence, "gate": False,
            "reasons": ["m3_unseen_action_class_context_heads_only"] if action is None else [],
            "state_vec": state_vec,
        }

    # ------------------------------------------------------------------ full request
    def submit(self, row: Mapping[str, Any], *, engine_timeout: bool = False, learn: bool = True) -> dict[str, Any]:
        """Score one event. `learn=False` scores it without advancing the subject's M3 state."""
        self.calls += 1
        event = {key: (value.item() if hasattr(value, "item") and not isinstance(value, str) else value) for key, value in dict(row).items()}
        names = self._names
        scores: dict[str, Any] = {
            name: self.pipe.models[name].score_row(event) for name in names if name not in ("m3_behavior", "m6_joint")
        }
        m3_state = None
        if self.m3 is not None:
            m3 = self._m3(str(event.get("subject_id", "")), event, learn=learn)
            scores["m3_behavior"] = m3
            m3_state = m3["state_vec"]
        if self.m6 is not None:
            scores["m6_joint"] = self.m6.score_row(event, m3_state=m3_state)
        trust = np.array([[scores[name]["trust"] if name == "m3_behavior" else float(scores[name].trust[0]) for name in names]])
        confidence = np.array([[scores[name]["confidence"] if name == "m3_behavior" else float(scores[name].confidence[0]) for name in names]])
        gates = {
            "m1_identity": bool(scores["m1_identity"].hard_gate[0]),
            "m2_device": bool(scores["m2_device"].hard_gate[0]),
            "m2_usb_surge": bool(scores["m2_device"].extras.get("extreme_usb_surge", np.array([False]))[0]),
            "m4_permission": bool(scores["m4_permission"].hard_gate[0]),
        }
        reason = hard_gate_for_row(event, gates, enabled=self.pipe.enabled_gates)
        ungated = float(self.pipe.fusion.fuse(trust, confidence)[0])
        session_acc = getattr(self.pipe, "session_risk", None)
        if session_acc is not None and session_acc.enabled and session_acc.is_fitted:
            ts_val = event.get("timestamp", 0.0)
            session_trust = session_acc.step_scalar(
                self._session_state,
                str(event.get("subject_id", "")),
                str(event.get("host_id", "")),
                timestamp_to_seconds(ts_val),
                str(event.get("action_canonical", "")),
                ungated,
                bool(reason),
                learn=learn,
                is_off_hours=bool(event.get("is_off_hours", False)),
                is_sup_host=bool(event.get("is_sup_host", False)),
            )
        else:
            session_trust = ungated
        fused = 0.0 if reason else session_trust

        result = FusedTrustResult(
            fused, 0.0, bool(reason), reason or None,
            {name: round(float(trust[0, i]), 6) for i, name in enumerate(names)},
        )
        action = self.policy.evaluate(result, event, engine_timeout=engine_timeout)
        return {
            "model_scores": {
                name: (
                    float(trust[0, i]),
                    float(confidence[0, i]),
                    list(scores[name].reasons[0]) if name != "m3_behavior" else list(scores[name]["reasons"]),
                )
                for i, name in enumerate(names)
            },
            "fused": result,
            "action": action,
            "event": event,
        }

    def replay(self, rows: pd.DataFrame) -> None:
        """Feed a chronological stream (e.g. a subject's earlier events) to build the states."""
        for row in rows.to_dict("records"):
            self.submit(row)


def warm_up(scorer: OnlineScorer, history: pd.DataFrame) -> None:
    """Build the M3 states from a subject's earlier events (chronological)."""
    scorer.replay(history.sort_values("timestamp", kind="stable"))
