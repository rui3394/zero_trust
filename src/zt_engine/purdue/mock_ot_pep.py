"""Three-layer Mock Full-Stack PEP: Outer T02 Gateway + DMZ Data Proxy + Inner OT Safety Guard."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from zt_engine.engine.mock_pep import DecisionAction, MockDualLayerPEP, PEPExecutionReceipt, PEPMode
from zt_engine.ot.schema import OT_STAGE_NAMES
from zt_engine.purdue.coordinator import PurdueDecision
from zt_engine.purdue.policy_ot_sazt import PurdueAction


@dataclass
class OTGuardReceipt:
    """Execution receipt emitted by the L0-L2 OT Safety Guard / PLC boundary controller."""

    stage: str
    ot_action: str
    stage_mode: str
    external_writes_blocked: bool
    production_running: bool
    rollback_applied: bool
    operator_verify_ticket: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class FullStackReceipt:
    """Unified L0-L5 enforcement receipt spanning T02, DMZ Proxy, and OT Safety Guard."""

    quadrant: str
    purdue_action: str
    it_receipt: PEPExecutionReceipt | None
    ot_receipt: OTGuardReceipt | None
    revoked_it_sessions: int
    revoke_latency_ms: float
    production_running: bool
    notes: list[str] = field(default_factory=list)


class OTSafetyGuardPEP:
    """Simulates the L0-L2 PLC/DCS Safety Guard enforcing SA-ZT non-disruptive protection."""

    def __init__(self, stages: tuple[str, ...] = OT_STAGE_NAMES) -> None:
        self.stages = tuple(stages)
        self.stage_state: dict[str, dict[str, Any]] = {
            st: {
                "mode": "AUTO_REMOTE",
                "external_writes_blocked": False,
                "production_running": True,  # SA-ZT invariant: never hard-stopped by AI alerts
                "last_safe_ts": 0.0,
                "verify_tickets": 0,
            }
            for st in self.stages
        }
        self.audit_log: list[dict[str, Any]] = []

    def enforce(self, stage: str, ot_action: str, *, now: float = 0.0, reason: str = "") -> OTGuardReceipt:
        target = stage if stage in self.stage_state else self.stages[0]
        st = self.stage_state[target]
        rollback = False
        ticket: str | None = None
        notes: list[str] = []

        if ot_action == "NORMAL_AUTO":
            st["mode"] = "AUTO_REMOTE"
            st["external_writes_blocked"] = False
            st["last_safe_ts"] = float(now)
            notes.append(f"{target}: nominal PLC/DCS closed-loop operation")
        elif ot_action == "HOLD_VERIFY":
            st["mode"] = "HOLD_VERIFY"
            st["external_writes_blocked"] = True
            st["verify_tickets"] += 1
            ticket = f"OT-VERIFY-{target}-{st['verify_tickets']:03d}"
            notes.append(f"{target}: setpoint held; DMZ writes paused; operator ticket {ticket} opened (production running)")
        elif ot_action == "LOCAL_SAFE_BYPASS":
            st["mode"] = "LOCAL_SAFE_BYPASS"
            st["external_writes_blocked"] = True
            notes.append(f"{target}: switched to local safety bypass controller; DMZ read-only (production running)")
        elif ot_action == "SAFE_ROLLBACK_HOLD":
            st["mode"] = "SAFE_ROLLBACK_HOLD"
            st["external_writes_blocked"] = True
            rollback = True
            notes.append(
                f"{target}: rolled back setpoints to last safe state (t={st['last_safe_ts']:.0f}s) "
                "and isolated remote write bus (production running)"
            )
        elif ot_action == "FAIL_SAFE_OPERATIONAL":
            st["mode"] = "FAIL_SAFE_OPERATIONAL"
            st["external_writes_blocked"] = True
            notes.append(f"{target}: engine timeout -> local PLC safety loop preserved, new remote writes blocked")
        else:
            raise ValueError(f"unsupported OT guard action: {ot_action}")

        # Hard SA-ZT non-disruption invariant
        st["production_running"] = True
        rec = OTGuardReceipt(
            stage=target,
            ot_action=ot_action,
            stage_mode=st["mode"],
            external_writes_blocked=bool(st["external_writes_blocked"]),
            production_running=True,
            rollback_applied=rollback,
            operator_verify_ticket=ticket,
            notes=notes,
        )
        self.audit_log.append(
            {
                "ts": float(now),
                "stage": target,
                "ot_action": ot_action,
                "mode": st["mode"],
                "production_running": True,
                "reason": reason,
            }
        )
        return rec


class MockFullStackPEP:
    """Combines Phase 1 `MockDualLayerPEP` (T02 + Data Proxy) with Phase 2 `OTSafetyGuardPEP`."""

    def __init__(
        self,
        *,
        mode: PEPMode = PEPMode.MODE2_DUAL_LAYER,
        default_ttl_sec: int = 300,
    ) -> None:
        self.it_pep = MockDualLayerPEP(mode=mode, default_ttl_sec=default_ttl_sec)
        self.ot_pep = OTSafetyGuardPEP()

    def enforce_decision(self, decision: PurdueDecision) -> FullStackReceipt:
        pol = decision.policy
        it_receipt: PEPExecutionReceipt | None = None
        ot_receipt: OTGuardReceipt | None = None
        revoked = 0
        revoke_ms = 0.0
        notes: list[str] = []

        # 1) Enforce on L3-L5 IT/DMZ plane (T02 Gateway + Data Proxy)
        if pol.purdue_action is PurdueAction.CROSS_LAYER_KILL_CHAIN_BLOCK and pol.revoke_it_subjects:
            t0 = time.perf_counter()
            for subj in pol.revoke_it_subjects:
                r = self.it_pep.enforce(
                    subj,
                    f"OT_STAGE_{pol.affected_stage or 'PLANT'}",
                    DecisionAction.REVOKE,
                    asset_sensitivity=1,
                    now=decision.timestamp_sec,
                )
                revoked += r.revoked_sessions
                it_receipt = r
            revoke_ms = (time.perf_counter() - t0) * 1000.0
            notes.append(
                f"T02 cross-layer kill-chain revocation for {list(pol.revoke_it_subjects)} "
                f"(revoked={revoked}, latency={revoke_ms:.4f} ms)"
            )
        elif decision.it_event is not None and pol.it_action is not None:
            ev = decision.it_event
            t0 = time.perf_counter()
            it_receipt = self.it_pep.enforce(
                ev.subject_id,
                ev.asset_id,
                pol.it_action,
                asset_sensitivity=int(ev.asset_sensitivity),
                now=decision.timestamp_sec,
            )
            if pol.it_action in (DecisionAction.BLOCK, DecisionAction.REVOKE):
                revoke_ms = (time.perf_counter() - t0) * 1000.0
                revoked = it_receipt.revoked_sessions
            notes.extend(it_receipt.notes)

        # 2) Enforce on L0-L2 OT Safety Guard (always non-disruptive)
        if decision.ot_verdict is not None or pol.ot_action != "NORMAL_AUTO":
            stage = pol.affected_stage or (decision.ot_verdict.anomalous_stage if decision.ot_verdict else "P1")
            ot_receipt = self.ot_pep.enforce(
                stage,
                pol.ot_action,
                now=decision.timestamp_sec,
                reason="; ".join(pol.reasons),
            )
            notes.extend(ot_receipt.notes)

        prod_ok = all(bool(s["production_running"]) for s in self.ot_pep.stage_state.values())
        return FullStackReceipt(
            quadrant=pol.quadrant.value,
            purdue_action=pol.purdue_action.value,
            it_receipt=it_receipt,
            ot_receipt=ot_receipt,
            revoked_it_sessions=revoked,
            revoke_latency_ms=float(revoke_ms),
            production_running=prod_ok,
            notes=notes,
        )
