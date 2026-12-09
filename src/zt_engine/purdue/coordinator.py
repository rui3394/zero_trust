"""Purdue L0-L5 strict-causal cross-layer coordinator (IT/DMZ sessions <-> OT physical stages)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from zt_engine.engine.mock_pep import DecisionAction
from zt_engine.ot.models import OTPhysicalVerdict
from zt_engine.purdue.policy_ot_sazt import PurduePolicyVerdict, SAZTPurduePolicyEngine


@dataclass(frozen=True)
class ITSessionEvent:
    """Normalized L3-L5 event verdict submitted to the Purdue cross-layer coordinator."""

    timestamp_sec: float
    subject_id: str
    role: str
    host_id: str
    asset_id: str
    asset_sensitivity: int
    domain: str
    action_canonical: str
    trust_score: float
    risk_score: float
    hard_gated: bool
    gate_reason: str
    it_action: DecisionAction
    target_ot_stages: tuple[str, ...] = ()


class AssetStageTopology:
    """Auditable mapping from L3-L5 hosts/domains/assets to L0-L2 physical plant stages (`P1..P4`)."""

    def __init__(
        self,
        *,
        host_to_stages: Mapping[str, Sequence[str]] | None = None,
        domain_to_stages: Mapping[str, Sequence[str]] | None = None,
        asset_prefix_to_stages: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.host_to_stages = {str(k): tuple(v) for k, v in (host_to_stages or {}).items()}
        self.domain_to_stages = {
            "3 - Manufacturing": ("P1", "P2", "P3"),
            "2 - ResearchAndEngineering": ("P1", "P4"),
            "Engineering_OT_DMZ": ("P1", "P2", "P3", "P4"),
            "SPEDIA_OT_DMZ": ("P1", "P2", "P3", "P4"),
            **{str(k): tuple(v) for k, v in (domain_to_stages or {}).items()},
        }
        self.asset_prefix_to_stages = {
            "P1_": ("P1",),
            "P2_": ("P2",),
            "P3_": ("P3",),
            "P4_": ("P4",),
            "PLC_BOILER": ("P1",),
            "DCS_TURBINE": ("P2",),
            "PLC_WATER": ("P3",),
            "HIL_SIM": ("P4",),
            **{str(k): tuple(v) for k, v in (asset_prefix_to_stages or {}).items()},
        }

    def resolve_stages(
        self,
        *,
        host_id: str = "",
        domain: str = "",
        asset_id: str = "",
        explicit_stages: Sequence[str] = (),
    ) -> tuple[str, ...]:
        if explicit_stages:
            return tuple(dict.fromkeys(str(s) for s in explicit_stages))
        if host_id in self.host_to_stages:
            return self.host_to_stages[host_id]
        for pref, st in self.asset_prefix_to_stages.items():
            if str(asset_id).upper().startswith(pref.upper()):
                return st
        if domain in self.domain_to_stages:
            return self.domain_to_stages[domain]
        return ()


@dataclass(frozen=True)
class PurdueDecision:
    """Full-stack L0-L5 correlated decision with joint kill-chain risk and attribution."""

    timestamp_sec: float
    policy: PurduePolicyVerdict
    joint_risk_score: float
    it_event: ITSessionEvent | None
    ot_verdict: OTPhysicalVerdict | None
    correlated_sessions: tuple[dict[str, Any], ...] = field(default_factory=tuple)


class PurdueCoordinator:
    """Strict-causal sliding-window correlator joining Phase 1 L3-L5 and Phase 2 L0-L2 verdicts.

    Causality guarantee: when scoring an OT tick at `t_ot`, ONLY IT/DMZ sessions with
    `0 <= t_ot - t_it <= correlation_window_sec` are eligible for correlation (zero lookahead).
    """

    def __init__(
        self,
        policy: SAZTPurduePolicyEngine | None = None,
        topology: AssetStageTopology | None = None,
        *,
        correlation_window_sec: float = 120.0,
    ) -> None:
        self.policy = policy or SAZTPurduePolicyEngine()
        self.topology = topology or AssetStageTopology()
        self.correlation_window_sec = float(correlation_window_sec)
        self._it_buffer: list[ITSessionEvent] = []
        self._last_ot_by_stage: dict[str, OTPhysicalVerdict] = {}

    def reset(self) -> None:
        self._it_buffer.clear()
        self._last_ot_by_stage.clear()

    def _prune_it_buffer(self, now_sec: float) -> None:
        cutoff = now_sec - self.correlation_window_sec
        self._it_buffer = [ev for ev in self._it_buffer if ev.timestamp_sec >= cutoff]

    @staticmethod
    def _joint_log_hazard_risk(it_risk: float, ot_risk: float) -> float:
        """Monotonic Noisy-OR / log-hazard joint risk in [0, 1] when IT and OT evidences co-occur."""
        r_it = float(min(max(it_risk, 0.0), 0.999999))
        r_ot = float(min(max(ot_risk, 0.0), 0.999999))
        # Independent survival product: 1 - (1 - r_it)(1 - r_ot)
        return float(1.0 - (1.0 - r_it) * (1.0 - r_ot))

    def ingest_it_event(
        self,
        event: ITSessionEvent,
        *,
        it_timeout: bool = False,
    ) -> PurdueDecision:
        """Record a scored L3-L5 event and return its L0-L5 coordinated decision."""
        stages = self.topology.resolve_stages(
            host_id=event.host_id,
            domain=event.domain,
            asset_id=event.asset_id,
            explicit_stages=event.target_ot_stages,
        )
        enriched = ITSessionEvent(
            timestamp_sec=event.timestamp_sec,
            subject_id=event.subject_id,
            role=event.role,
            host_id=event.host_id,
            asset_id=event.asset_id,
            asset_sensitivity=event.asset_sensitivity,
            domain=event.domain,
            action_canonical=event.action_canonical,
            trust_score=event.trust_score,
            risk_score=event.risk_score,
            hard_gated=event.hard_gated,
            gate_reason=event.gate_reason,
            it_action=event.it_action,
            target_ot_stages=stages,
        )
        self._it_buffer.append(enriched)
        self._prune_it_buffer(enriched.timestamp_sec)

        # Check if any mapped target OT stage ALREADY has a recent causal anomaly (t_ot <= t_it)
        matched_ot: OTPhysicalVerdict | None = None
        for st in stages:
            prev = self._last_ot_by_stage.get(st)
            if prev is not None and 0.0 <= enriched.timestamp_sec - prev.timestamp_sec <= self.correlation_window_sec:
                if matched_ot is None or prev.risk_score > matched_ot.risk_score:
                    matched_ot = prev

        corr: tuple[dict[str, Any], ...] = ()
        if matched_ot is not None:
            corr = (
                {
                    "subject_id": enriched.subject_id,
                    "role": enriched.role,
                    "host_id": enriched.host_id,
                    "action": enriched.it_action.value,
                    "risk_score": enriched.risk_score,
                    "hard_gated": enriched.hard_gated,
                    "lag_sec": float(enriched.timestamp_sec - matched_ot.timestamp_sec),
                    "target_stages": list(stages),
                },
            )

        pol = self.policy.evaluate(
            it_action=enriched.it_action,
            it_risk=enriched.risk_score,
            it_event={
                "subject_id": enriched.subject_id,
                "subject_role_tier": enriched.role,
                "asset_sensitivity": enriched.asset_sensitivity,
            },
            ot_verdict=matched_ot,
            correlated_it_sessions=corr,
            it_timeout=it_timeout,
            ot_timeout=False,
        )
        joint = self._joint_log_hazard_risk(enriched.risk_score, matched_ot.risk_score if matched_ot else 0.0)
        return PurdueDecision(
            timestamp_sec=enriched.timestamp_sec,
            policy=pol,
            joint_risk_score=joint,
            it_event=enriched,
            ot_verdict=matched_ot,
            correlated_sessions=corr,
        )

    def ingest_ot_verdict(
        self,
        ot: OTPhysicalVerdict,
        *,
        ot_timeout: bool = False,
    ) -> PurdueDecision:
        """Score an OT tick against strictly past L3-L5 sessions in the causal window."""
        if ot.anomalous_stage:
            self._last_ot_by_stage[ot.anomalous_stage] = ot
        self._prune_it_buffer(ot.timestamp_sec)

        # Strictly causal lookup: ONLY IT sessions with 0 <= t_ot - t_it <= correlation_window_sec
        matched: list[dict[str, Any]] = []
        max_it_risk = 0.0
        for ev in self._it_buffer:
            lag = ot.timestamp_sec - ev.timestamp_sec
            if lag < 0.0 or lag > self.correlation_window_sec:
                continue
            if ot.anomalous_stage and ev.target_ot_stages and ot.anomalous_stage not in ev.target_ot_stages:
                continue
            max_it_risk = max(max_it_risk, ev.risk_score)
            matched.append(
                {
                    "subject_id": ev.subject_id,
                    "role": ev.role,
                    "host_id": ev.host_id,
                    "asset_id": ev.asset_id,
                    "action": ev.it_action.value,
                    "risk_score": ev.risk_score,
                    "hard_gated": ev.hard_gated,
                    "gate_reason": ev.gate_reason,
                    "lag_sec": round(float(lag), 2),
                    "target_stages": list(ev.target_ot_stages),
                }
            )

        pol = self.policy.evaluate(
            it_action=None,
            it_risk=max_it_risk,
            it_event=None,
            ot_verdict=ot,
            correlated_it_sessions=tuple(matched),
            it_timeout=False,
            ot_timeout=ot_timeout,
        )
        joint = self._joint_log_hazard_risk(max_it_risk, ot.risk_score)
        return PurdueDecision(
            timestamp_sec=ot.timestamp_sec,
            policy=pol,
            joint_risk_score=joint,
            it_event=None,
            ot_verdict=ot,
            correlated_sessions=tuple(matched),
        )
