"""SA-ZT non-disruptive consequence-aware policy engine across Purdue L0-L5 (IT -> DMZ -> OT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from zt_engine.engine.mock_pep import DecisionAction
from zt_engine.ot.models import OTPhysicalVerdict
from zt_engine.schema import AssetSensitivity, RoleTier


class PurdueAction(str, Enum):
    """Unified L0-L5 enforcement actions preserving non-disruptive OT operation."""

    ALLOW = "ALLOW"
    MASK = "MASK"
    STEP_UP_AUTH = "STEP_UP_AUTH"
    BLOCK = "BLOCK"
    REVOKE = "REVOKE"
    # L0-L2 non-disruptive OT safety actions (NEVER hard-stop PLC loops on AI alerts)
    OT_VERIFY_AND_HOLD = "OT_VERIFY_AND_HOLD"
    OT_SAFE_BYPASS_READONLY = "OT_SAFE_BYPASS_READONLY"
    # Cross-layer IT -> DMZ -> OT kill-chain severing (revoke L3/DMZ session + safe OT rollback)
    CROSS_LAYER_KILL_CHAIN_BLOCK = "CROSS_LAYER_KILL_CHAIN_BLOCK"


class PurdueQuadrant(str, Enum):
    """Five-quadrant SA-ZT L0-L5 risk space + timeout boundary mode."""

    Q0_NORMAL = "Q0_NORMAL"
    Q1_IT_ONLY = "Q1_IT_ONLY"
    Q2_OT_MILD_HOLD = "Q2_OT_MILD_HOLD"
    Q3_OT_SEVERE_BYPASS = "Q3_OT_SEVERE_BYPASS"
    Q4_CROSS_LAYER_KILL_CHAIN = "Q4_CROSS_LAYER_KILL_CHAIN"
    TIMEOUT_FAILSAFE = "TIMEOUT_FAILSAFE"


@dataclass(frozen=True)
class PurduePolicyVerdict:
    """Structured SA-ZT decision split cleanly for IT/DMZ (T02 + Data Proxy) and OT Safety Guard."""

    quadrant: PurdueQuadrant
    purdue_action: PurdueAction
    it_action: DecisionAction | None
    ot_action: str  # "NORMAL_AUTO" | "HOLD_VERIFY" | "LOCAL_SAFE_BYPASS" | "SAFE_ROLLBACK_HOLD" | "FAIL_SAFE_OPERATIONAL"
    revoke_it_subjects: tuple[str, ...] = ()
    affected_stage: str = ""
    production_disrupted: bool = False  # Hard SA-ZT safety invariant: always False under automated enforcement
    reasons: tuple[str, ...] = field(default_factory=tuple)


class SAZTPurduePolicyEngine:
    """Maps L3-L5 trust verdicts + L0-L2 physical verdicts + cross-layer links into non-disruptive actions.

    Core SA-ZT invariant (arXiv:2609.28170):
    - Automated OT anomaly detection NEVER kills the PLC control loop (`production_disrupted == False`).
    - Pure OT mild/moderate deviation -> `OT_VERIFY_AND_HOLD` (lock setpoint, request operator verification).
    - Pure OT severe/persistent deviation or invariant breach -> `OT_SAFE_BYPASS_READONLY` (local safe fallback).
    - Correlated IT/DMZ abnormal session + OT stage deviation -> `CROSS_LAYER_KILL_CHAIN_BLOCK`
      (millisecond T02 REVOKE of L3/DMZ session + safe OT setpoint rollback/hold).
    - Engine timeout: `c1`/admin IT -> `Fail-Close (BLOCK)`; OT control -> `Fail-Safe-Operational`.
    """

    def __init__(
        self,
        *,
        ot_mild_risk: float = 0.55,
        ot_severe_risk: float = 0.80,
        ot_severe_persistence_ticks: int = 10,
        it_elevated_actions: tuple[str, ...] = ("STEP_UP_AUTH", "MASK", "BLOCK", "REVOKE"),
        it_elevated_risk: float = 0.30,
    ) -> None:
        self.ot_mild_risk = float(ot_mild_risk)
        self.ot_severe_risk = float(ot_severe_risk)
        self.ot_severe_persistence_ticks = max(1, int(ot_severe_persistence_ticks))
        self.it_elevated_actions = frozenset(it_elevated_actions)
        self.it_elevated_risk = float(it_elevated_risk)

    def _is_ot_severe(self, ot: OTPhysicalVerdict) -> bool:
        if ot.hard_gated:
            return True
        if ot.risk_score >= self.ot_severe_risk and ot.persistence_ticks >= self.ot_severe_persistence_ticks:
            return True
        # Multi-stage simultaneous severe coupling disturbance
        high_stages = sum(1 for v in ot.stage_scores.values() if v >= 4.0)
        if high_stages >= 2 and ot.alert_active and ot.persistence_ticks >= max(3, self.ot_severe_persistence_ticks // 2):
            return True
        return False

    def _is_ot_anomalous(self, ot: OTPhysicalVerdict) -> bool:
        return bool(ot.alert_active or ot.hard_gated or ot.risk_score >= self.ot_mild_risk)

    def evaluate(
        self,
        *,
        it_action: DecisionAction | None = None,
        it_risk: float = 0.0,
        it_event: Mapping[str, Any] | None = None,
        ot_verdict: OTPhysicalVerdict | None = None,
        correlated_it_sessions: tuple[Mapping[str, Any], ...] = (),
        it_timeout: bool = False,
        ot_timeout: bool = False,
    ) -> PurduePolicyVerdict:
        """Evaluate the 2D IT x OT non-disruptive SA-ZT policy matrix."""
        reasons: list[str] = []

        # 0) Timeout / link-degradation boundary handling (Fail-Close c1/admin IT vs Fail-Safe-Operational OT)
        if it_timeout or ot_timeout:
            resolved_it: DecisionAction | None = it_action
            if it_timeout and it_event is not None:
                sens = int(it_event.get("asset_sensitivity", AssetSensitivity.C3_LOW) or 3)
                role = str(it_event.get("subject_role_tier", ""))
                if sens == AssetSensitivity.C1_HIGH or role == RoleTier.IT_ADMIN.value:
                    resolved_it = DecisionAction.BLOCK
                    reasons.append("it_timeout_fail_close_c1_or_admin")
                else:
                    resolved_it = DecisionAction.STEP_UP_AUTH
                    reasons.append("it_timeout_step_up_non_c1")
            ot_act = "FAIL_SAFE_OPERATIONAL" if ot_timeout else "NORMAL_AUTO"
            if ot_timeout:
                reasons.append("ot_timeout_fail_safe_operational_local_loop_maintained")
            purdue_act = (
                PurdueAction.BLOCK
                if resolved_it is DecisionAction.BLOCK
                else (PurdueAction.OT_SAFE_BYPASS_READONLY if ot_timeout else PurdueAction.STEP_UP_AUTH)
            )
            return PurduePolicyVerdict(
                quadrant=PurdueQuadrant.TIMEOUT_FAILSAFE,
                purdue_action=purdue_act,
                it_action=resolved_it,
                ot_action=ot_act,
                affected_stage=ot_verdict.anomalous_stage if ot_verdict else "",
                production_disrupted=False,
                reasons=tuple(reasons),
            )

        ot_anom = ot_verdict is not None and self._is_ot_anomalous(ot_verdict)
        ot_sev = ot_verdict is not None and self._is_ot_severe(ot_verdict)

        # Check whether any causally correlated IT/DMZ session targeting this OT stage is elevated
        elevated_sessions = [
            s
            for s in correlated_it_sessions
            if (
                str(s.get("action", "ALLOW")) in self.it_elevated_actions
                or float(s.get("risk_score", 0.0)) >= self.it_elevated_risk
                or bool(s.get("hard_gated", False))
            )
        ]

        # Q4: Cross-Layer IT -> DMZ -> OT Kill-Chain (highest-value synergistic detection & disruption!)
        if ot_anom and elevated_sessions:
            subjects = tuple(dict.fromkeys(str(s["subject_id"]) for s in elevated_sessions if s.get("subject_id")))
            stage = ot_verdict.anomalous_stage if ot_verdict else ""
            reasons.append(f"cross_layer_kill_chain_stage={stage}")
            reasons.append(f"correlated_elevated_it_sessions={len(elevated_sessions)}")
            if ot_verdict and ot_verdict.gate_reasons:
                reasons.extend(ot_verdict.gate_reasons[:3])
            return PurduePolicyVerdict(
                quadrant=PurdueQuadrant.Q4_CROSS_LAYER_KILL_CHAIN,
                purdue_action=PurdueAction.CROSS_LAYER_KILL_CHAIN_BLOCK,
                it_action=DecisionAction.REVOKE,
                ot_action="SAFE_ROLLBACK_HOLD",
                revoke_it_subjects=subjects,
                affected_stage=stage,
                production_disrupted=False,
                reasons=tuple(reasons),
            )

        # Q3: Pure OT Severe / Persistent / Invariant Breach -> Safe Bypass + DMZ Read-Only (NO plant hard stop!)
        if ot_sev and ot_verdict is not None:
            reasons.append(f"ot_severe_deviation_stage={ot_verdict.anomalous_stage}")
            reasons.append(f"persistence_ticks={ot_verdict.persistence_ticks}")
            if ot_verdict.gate_reasons:
                reasons.extend(ot_verdict.gate_reasons[:3])
            return PurduePolicyVerdict(
                quadrant=PurdueQuadrant.Q3_OT_SEVERE_BYPASS,
                purdue_action=PurdueAction.OT_SAFE_BYPASS_READONLY,
                it_action=it_action,
                ot_action="LOCAL_SAFE_BYPASS",
                affected_stage=ot_verdict.anomalous_stage,
                production_disrupted=False,
                reasons=tuple(reasons),
            )

        # Q2: Pure OT Mild / Transient Deviation -> Setpoint Hold + Operator Dual-Verify (NO plant hard stop!)
        if ot_anom and ot_verdict is not None:
            reasons.append(f"ot_mild_deviation_stage={ot_verdict.anomalous_stage}")
            reasons.append("sa_zt_non_disruptive_hold_and_verify")
            return PurduePolicyVerdict(
                quadrant=PurdueQuadrant.Q2_OT_MILD_HOLD,
                purdue_action=PurdueAction.OT_VERIFY_AND_HOLD,
                it_action=it_action,
                ot_action="HOLD_VERIFY",
                affected_stage=ot_verdict.anomalous_stage,
                production_disrupted=False,
                reasons=tuple(reasons),
            )

        # Q1: Pure L3-L5 IT Anomaly -> preserve Phase 1 IT enforcement untouched, leave OT loop completely intact
        if it_action is not None and it_action is not DecisionAction.ALLOW:
            reasons.append(f"it_only_enforcement={it_action.value}")
            subjects = ()
            if it_action in (DecisionAction.BLOCK, DecisionAction.REVOKE) and it_event and it_event.get("subject_id"):
                subjects = (str(it_event["subject_id"]),)
            return PurduePolicyVerdict(
                quadrant=PurdueQuadrant.Q1_IT_ONLY,
                purdue_action=PurdueAction(it_action.value),
                it_action=it_action,
                ot_action="NORMAL_AUTO",
                revoke_it_subjects=subjects,
                affected_stage="",
                production_disrupted=False,
                reasons=tuple(reasons),
            )

        # Q0: Normal steady-state across L0-L5
        return PurduePolicyVerdict(
            quadrant=PurdueQuadrant.Q0_NORMAL,
            purdue_action=PurdueAction.ALLOW,
            it_action=it_action or DecisionAction.ALLOW,
            ot_action="NORMAL_AUTO",
            affected_stage="",
            production_disrupted=False,
            reasons=("l0_l5_nominal",),
        )
