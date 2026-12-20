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
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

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
    """Incremental per-subject M3 cache: Layer-1/2 graph inputs, keys, and GRU hidden state."""

    __slots__ = ("e1", "e2", "hosts", "assets", "i1", "i2", "keys", "codes", "hidden", "depth")

    def __init__(self, near: int, far: int, gcn_dim: int, key_dim: int, hidden_dim: int, device: torch.device) -> None:
        self.e1 = _RingTensor(near, gcn_dim, dtype=torch.float32, device=device)
        self.e2 = _RingTensor(near, gcn_dim, dtype=torch.float32, device=device)
        self.hosts = _RingTensor(near, 0, dtype=torch.long, device=device)
        self.assets = _RingTensor(near, 0, dtype=torch.long, device=device)
        self.i1 = _RingTensor(far, gcn_dim, dtype=torch.float32, device=device)
        self.i2 = _RingTensor(far, gcn_dim, dtype=torch.float32, device=device)
        self.keys = _RingTensor(far, key_dim, dtype=torch.float32, device=device)
        self.codes: dict[str, int] = {}
        self.hidden = torch.zeros(1, hidden_dim, dtype=torch.float32, device=device)
        self.depth = 0


class OnlineScorer:
    """Evaluates one request at a time, causally, from a plain mapping of the event's columns."""

    def __init__(self, pipeline: Any) -> None:
        self.pipe = pipeline
        self.m3 = pipeline.models["m3_behavior"]
        # The second-order joint channel is scored right after M3, from M3's causal state.
        self.m6 = pipeline.models.get("m6_joint") if "m6_joint" in getattr(pipeline, "active_models", MODEL_NAMES) else None
        self._names = EXTENDED_MODEL_NAMES if self.m6 is not None else MODEL_NAMES
        self.policy: SAZTPolicyEngine = pipeline.policy
        self.states: dict[str, _SubjectState] = {}
        self._session_state: dict[tuple[str, str], Any] = {}
        self.calls = 0

        # Precompute immutable eval-time M3 constants once to keep the per-request hot path minimal.
        net = self.m3.net
        net.eval()
        self._device = self.m3.device
        self._near = int(net.explicit_window)
        self._far = int(net.implicit_window)
        self._gcn_dim = int(net.explicit_1.out_features)
        self._key_dim = int(net.key.out_features)
        self._inv_sqrt_k = 1.0 / math.sqrt(self._key_dim)
        with torch.inference_mode():
            decay_val = float(F.softplus(net.decay))
            self._decay_offsets = decay_val * torch.arange(self._far - 1, -1, -1, dtype=torch.float32, device=self._device)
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
            state = _SubjectState(self._near, self._far, self._gcn_dim, self._key_dim, m3.hidden_dim, self._device)
            if learn:
                self.states[subject] = state

        h_key = f"h:{row.get('host_id', '')}"
        a_key = f"a:{row.get('asset_id', '')}"
        host_code = state.codes.setdefault(h_key, len(state.codes)) if learn else state.codes.get(h_key, -2)
        asset_code = state.codes.setdefault(a_key, len(state.codes)) if learn else state.codes.get(a_key, -2)

        with torch.inference_mode():
            # 1) Single-row embedding + 4 linear projections (O(1), independent of window length).
            x = net.embed(self._cat_buf, self._num_buf)  # (hidden_dim,)
            e1_in_t = net.explicit_1(x)
            i1_in_t = net.implicit_1(x)
            q_t = net.query(x)
            k_t = net.key(x)

            # 2) Explicit 2-layer causal graph step over trailing <= explicit_window cached rows.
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

            # 3) Implicit 2-layer causal graph step over trailing <= implicit_window cached rows.
            i1_win = state.i1.append_and_view(i1_in_t)
            k_win = state.keys.append_and_view(k_t)
            p = i1_win.shape[0]
            attn_logits = torch.mv(k_win, q_t) * self._inv_sqrt_k - self._decay_offsets[self._far - p :]
            attn = torch.softmax(attn_logits, dim=-1)
            imp_l1 = F.relu(torch.mv(i1_win.t(), attn))
            i2_win = state.i2.append_and_view(net.implicit_2(imp_l1))
            imp_l2 = F.relu(torch.mv(i2_win.t(), attn))

            # 4) Gated fusion + LayerNorm -> 1-step GRU update.
            gate = torch.sigmoid(net.fuse_gate(torch.cat((exp_l2, imp_l2), dim=-1)))
            node = net.norm(gate * exp_l2 + (1.0 - gate) * imp_l2)

            # Decode strictly from the state *before* absorbing this event.
            if state.depth == 0:
                logits = self._init_logits
            else:
                dec = net.decode(net.bi_proj(state.hidden))
                logits = {name: head[0] for name, head in dec.items()}

            next_hidden = net.gru_step(state.hidden, node)
            vector = F.normalize(net.bi_proj(next_hidden)[0], dim=-1)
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
            for ring in (state.e1, state.e2, state.hosts, state.assets, state.i1, state.i2, state.keys):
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
        scores = {name: self.pipe.models[name].score_row(event) for name in names if name not in ("m3_behavior", "m6_joint")}
        m3 = self._m3(str(event.get("subject_id", "")), event, learn=learn)
        scores["m3_behavior"] = m3
        if self.m6 is not None:
            scores["m6_joint"] = self.m6.score_row(event, m3_state=m3["state_vec"])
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
