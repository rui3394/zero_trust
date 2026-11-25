"""Single-request online path: five models -> hard gates -> fusion -> SA-ZT, with no pandas on the hot path.

Every request is scored by the same model code as the batch evaluation (`score_columns` receives
one-element arrays, the M3 network runs the same graph / GRU cell on the trailing window), so
`OnlineScorer.submit` and `TrustPipeline.score` agree up to floating-point accumulation. M3 keeps
an incremental state per subject: the embedded rows of its trailing window and the GRU hidden
state, which is why a request costs one embedding lookup, one small graph aggregation and one
recurrent step instead of rebuilding a DataFrame and re-encoding a window.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from zt_engine.engine.gates import hard_gate_for_row
from zt_engine.engine.policy_sazt import SAZTPolicyEngine
from zt_engine.models.features import ROLE_INDEX

MODEL_NAMES: tuple[str, ...] = ("m1_identity", "m2_device", "m3_behavior", "m4_permission", "m5_context")


def _bce(logit: torch.Tensor, target: bool) -> float:
    """Binary cross-entropy with logits: `softplus(z) - z * y`."""
    z = float(logit)
    return float(torch.nn.functional.softplus(logit)) - z * float(bool(target))


class _SubjectState:
    __slots__ = ("rows", "hosts", "assets", "codes", "hidden", "depth")

    def __init__(self, window: int, hidden: torch.Tensor) -> None:
        self.rows: deque[torch.Tensor] = deque(maxlen=window)
        self.hosts: deque[int] = deque(maxlen=window)
        self.assets: deque[int] = deque(maxlen=window)
        self.codes: dict[str, int] = {}
        self.hidden = hidden
        self.depth = 0


class OnlineScorer:
    """Evaluates one request at a time, causally, from a plain mapping of the event's columns."""

    def __init__(self, pipeline: Any) -> None:
        self.pipe = pipeline
        self.m3 = pipeline.models["m3_behavior"]
        self.policy: SAZTPolicyEngine = pipeline.policy
        self.states: dict[str, _SubjectState] = {}
        self.calls = 0

    def reset(self) -> None:
        self.states.clear()
        self.calls = 0

    # ------------------------------------------------------------------ M3 incremental state
    def _m3(self, subject: str, row: Mapping[str, Any]) -> dict[str, Any]:
        m3, spec, net = self.m3, self.m3.spec, self.m3.net
        action = spec.action_index.get(str(row.get("action_canonical", "")))
        cat = np.array([[
            ROLE_INDEX.get(str(row.get("subject_role_tier", "")), 0),
            spec.domain_index.get(str(row.get("subject_domain", "")), 0),
            0 if action is None else action + 1,
            int(row.get("asset_sensitivity", 3) or 0),
            int(row.get("host_class", 0) or 0) + 1,
            spec.asset_cluster_index.get(str(row.get("asset_id", "")), 0),
        ]], dtype=np.int64)
        hour = float(row.get("hour_of_day", 12))
        num = np.array([[
            math.sin(2 * math.pi * hour / 24.0), math.cos(2 * math.pi * hour / 24.0),
            float(bool(row.get("is_off_hours", False))), float(bool(row.get("is_weekend", False))),
            float(bool(row.get("exfil_channel_flag", False))), float(bool(row.get("cross_domain_flag", False))),
            float(row.get("log_time_gap", 0.0) or 0.0), math.log1p(float(row.get("recent_cross_host_count", 0) or 0.0)) / 3.0,
        ]], dtype=np.float32)
        state = self.states.get(subject)
        if state is None:
            state = self.states[subject] = _SubjectState(
                net.implicit_window, torch.zeros(1, self.m3.hidden_dim, device=self.m3.device)
            )
        host_code = state.codes.setdefault(f"h:{row.get('host_id', '')}", len(state.codes))
        asset_code = state.codes.setdefault(f"a:{row.get('asset_id', '')}", len(state.codes))
        with torch.inference_mode():
            x = net.embed(torch.from_numpy(cat).to(self.m3.device)[None], torch.from_numpy(num).to(self.m3.device)[None])  # (1,1,d)
            hosts = torch.tensor([[*state.hosts, host_code]], dtype=torch.long, device=self.m3.device)
            assets = torch.tensor([[*state.assets, asset_code]], dtype=torch.long, device=self.m3.device)
            window = torch.cat([*state.rows, x], dim=1) if state.rows else x
            node = net.node_features(window, hosts, assets, torch.ones(1, window.shape[1], device=self.m3.device))[:, -1]
            # Decode from the state *before* this event (strictly causal), then absorb the event.
            if state.depth == 0:  # first event of a subject: the learnable initial state
                logits = {name: head[0] for name, head in net.initial_logits(1).items()}
            else:
                logits = net.decode(net.bi_proj(state.hidden))
            target_action = action if action is not None else 0
            probabilities = {name: torch.softmax(logits[name][0], -1) for name in ("action", "host_class", "asset_sensitivity")}
            nll = np.array([
                -math.log(max(float(probabilities["action"][target_action]), 1e-12)) if action is not None else 0.0,
                -math.log(max(float(probabilities["host_class"][min(max(int(row.get("host_class", 0) or 0), 0), 4)]), 1e-12)),
                -math.log(max(float(probabilities["asset_sensitivity"][min(max(int(row.get("asset_sensitivity", 3) or 3), 1), 3) - 1]), 1e-12)),
                _bce(logits["binary"][0, 0], bool(row.get("exfil_channel_flag", False))),
                _bce(logits["binary"][0, 1], bool(row.get("is_off_hours", False))),
            ])
            state.hidden = net.gru_step(state.hidden, node[0])
            vector = torch.nn.functional.normalize(net.bi_proj(state.hidden)[0], dim=-1)
            prototype = torch.nn.functional.normalize(net.prototypes, dim=-1)[cat[0, 0]]
            dev = float(1.0 - (vector * prototype).sum())
        state.rows.append(x)  # (1, 1, d): concatenated along the time axis
        state.hosts.append(host_code)
        state.assets.append(asset_code)
        depth = state.depth
        state.depth += 1
        self.last = {"nll": nll, "dev": dev, "depth": depth, "unseen": action is None}
        trust, confidence, _ = self.m3._trust(nll[None], np.array([dev]), np.array([depth]), np.array([action is None]), np.array([str(row.get("subject_role_tier", ""))]))
        return {
            "trust": float(trust[0]), "confidence": float(confidence[0]), "gate": False,
            "reasons": ["m3_unseen_action_class_context_heads_only"] if action is None else [],
        }

    # ------------------------------------------------------------------ full request
    def submit(self, row: Mapping[str, Any], *, engine_timeout: bool = False, learn: bool = True) -> dict[str, Any]:
        """Score one event. `learn=False` scores it without advancing the subject's M3 state."""
        self.calls += 1
        event = {key: (value.item() if hasattr(value, "item") and not isinstance(value, str) else value) for key, value in dict(row).items()}
        scores = {name: self.pipe.models[name].score_row(event) for name in MODEL_NAMES if name != "m3_behavior"}
        m3 = self._m3(str(event.get("subject_id", "")), event)
        scores["m3_behavior"] = m3
        trust = np.array([[scores[name]["trust"] if name == "m3_behavior" else float(scores[name].trust[0]) for name in MODEL_NAMES]])
        confidence = np.array([[scores[name]["confidence"] if name == "m3_behavior" else float(scores[name].confidence[0]) for name in MODEL_NAMES]])
        gates = {
            "m1_identity": bool(scores["m1_identity"].hard_gate[0]),
            "m2_device": bool(scores["m2_device"].hard_gate[0]),
            "m4_permission": bool(scores["m4_permission"].hard_gate[0]),
        }
        reason = hard_gate_for_row(event, gates, enabled=self.pipe.enabled_gates)
        fused = 0.0 if reason else float(self.pipe.fusion.fuse(trust, confidence)[0])
        from zt_engine.engine.fusion import FusedTrustResult

        result = FusedTrustResult(
            fused, 0.0, bool(reason), reason or None,
            {name: round(float(trust[0, i]), 6) for i, name in enumerate(MODEL_NAMES)},
        )
        action = self.policy.evaluate(result, event, engine_timeout=engine_timeout)
        return {
            "model_scores": {
                name: (
                    float(trust[0, i]),
                    float(confidence[0, i]),
                    list(scores[name].reasons[0]) if name != "m3_behavior" else list(scores[name]["reasons"]),
                )
                for i, name in enumerate(MODEL_NAMES)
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
