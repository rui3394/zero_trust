"""Mock Dual-Layer PEP simulator (Outer T02 L3/L4 Gateway + Inner App/Data Proxy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from zt_engine.schema import AssetSensitivity

GATEWAY_ACTIONS = frozenset({"ALLOW", "STEP_UP_AUTH", "BLOCK", "REVOKE"})  # what T02 can actually do
CONTENT_ACTIONS = frozenset({"MASK"})  # field-level actions only the inner data proxy can execute


class DecisionAction(str, Enum):
    """Unified PDP/PEP enforcement and capability-feedback actions."""

    ALLOW = "ALLOW"
    MASK = "MASK"
    STEP_UP_AUTH = "STEP_UP_AUTH"
    BLOCK = "BLOCK"
    REVOKE = "REVOKE"
    UNSUPPORTED_ACTION = "UNSUPPORTED_ACTION"


class PEPMode(str, Enum):
    """Deployment modes aligning with T01/T02 architecture boundaries."""

    MODE1_GATEWAY_ONLY = "MODE1_GATEWAY_ONLY"
    MODE2_DUAL_LAYER = "MODE2_DUAL_LAYER"


@dataclass
class PEPExecutionReceipt:
    """Structured audit receipt returned by outer T02 gateway and/or inner data proxy."""

    requested_action: DecisionAction
    executed_action: DecisionAction
    mode: PEPMode
    cache_hit: bool = False
    fallback_triggered: bool = False
    revoked_sessions: int = 0
    notes: list[str] = field(default_factory=list)


def conservative_fallback(action: DecisionAction, sensitivity: int) -> DecisionAction:
    """Never silently allow: an unsupported content action is degraded to what T02 can enforce."""
    if action in GATEWAY_ACTIONS:
        return action
    if sensitivity == AssetSensitivity.C1_HIGH:
        return DecisionAction.BLOCK
    return DecisionAction.STEP_UP_AUTH


class MockDualLayerPEP:
    """Simulates Mode 1 (T02 gateway only) vs Mode 2 (T02 gateway + inner proxy) enforcement."""

    def __init__(self, mode: PEPMode = PEPMode.MODE2_DUAL_LAYER, *, default_ttl_sec: int = 300) -> None:
        self.mode = mode
        self.default_ttl_sec = default_ttl_sec
        self.session_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self.clock: float = 0.0
        self.invalidation_log: list[dict[str, Any]] = []

    def _now(self, now: float | None) -> float:
        if now is not None:
            self.clock = max(self.clock, float(now))
        return self.clock

    def _revoke_subject(self, subject_id: str) -> int:
        keys = [k for k in self.session_cache if k[0] == subject_id]
        for k in keys:
            del self.session_cache[k]
        return len(keys)

    def enforce(
        self,
        subject_id: str,
        asset_id: str,
        action: DecisionAction,
        *,
        asset_sensitivity: int,
        now: float | None = None,
    ) -> PEPExecutionReceipt:
        """Enforce decision across outer T02 and inner proxy with conservative Mode-1 fallback."""
        action = DecisionAction(action)
        timestamp = self._now(now)
        key = (subject_id, asset_id)
        receipt = PEPExecutionReceipt(requested_action=action, executed_action=action, mode=self.mode)

        if action in (DecisionAction.BLOCK, DecisionAction.REVOKE):
            # High risk: T02 tears down the in-flight SDP session (all cached flows of the subject).
            receipt.executed_action = DecisionAction.REVOKE
            receipt.revoked_sessions = self._revoke_subject(subject_id)
            self.session_cache.pop(key, None)
            receipt.notes.append("T02 session revoked" if receipt.revoked_sessions else "T02 flow denied (no cached session)")
            return receipt

        cached = self.session_cache.get(key)
        if cached and timestamp < cached["expires"] and cached["sensitivity"] == int(asset_sensitivity):
            if cached["decision"] == action.value:
                receipt.executed_action = DecisionAction(cached["executed"])
                receipt.cache_hit = True
                receipt.notes.append("T02 TTL cache hit")
                return receipt
            del self.session_cache[key]

        executed = action
        if action in CONTENT_ACTIONS:
            if self.mode is PEPMode.MODE2_DUAL_LAYER:
                executed = action
                receipt.notes.append("inner data proxy applied field-level masking")
            else:
                executed = DecisionAction.UNSUPPORTED_ACTION
                receipt.notes.append("T02 reported UNSUPPORTED_ACTION for a content-level request")
                executed = conservative_fallback(action, int(asset_sensitivity))
                receipt.fallback_triggered = True
                receipt.notes.append(f"T01 conservative fallback -> {executed.value}")
        elif action is DecisionAction.STEP_UP_AUTH:
            receipt.notes.append("T02 challenged the tunnel (re-authentication)")
        else:
            receipt.notes.append("T02 forwarded the flow")
        self.session_cache[key] = {
            "decision": action.value,
            "executed": executed.value,
            "sensitivity": int(asset_sensitivity),
            "expires": timestamp + self.default_ttl_sec,
        }
        receipt.executed_action = executed
        return receipt

    def invalidate_on_label_upgrade(self, asset_id: str, new_sensitivity: int) -> int:
        """Actively revoke/invalidate cached T02 tunnel TTL entries when `c2 -> c1` upgrade occurs."""
        keys = [k for k in self.session_cache if k[1] == asset_id]
        # Every subject holding a cached flow on the upgraded asset loses all of its sessions.
        revoked = sum(self._revoke_subject(subject) for subject in sorted({k[0] for k in keys}))
        self.invalidation_log.append({"asset_id": asset_id, "new_sensitivity": int(new_sensitivity), "revoked": revoked})
        return revoked
