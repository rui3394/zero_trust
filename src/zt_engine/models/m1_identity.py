"""M1: Subject identity trust model (LDAP status, departure state, and auth reputation)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask

BASE_TRUST = 0.95
IDLE_CONFIDENCE = 0.25  # routine active-LDAP event with no auth/session anomaly (avoids diluting M3/M5)
ALERT_CONFIDENCE = 0.90  # high epistemic confidence when identity/auth anomaly evidence is present
ABSENT_ONE_MONTH_TRUST = 0.4  # residual activity in the month right after leaving is common
RARE_MISMATCH_TRUST = 0.3
COMMON_MISMATCH_TRUST = 0.7
COMMON_MISMATCH_RATE = 0.05
LOGIN_FAIL_TRUST = 0.3
DEPARTED_STREAK_GATE = 2  # >= 2 consecutive roster-less months -> departed account still active
UNKNOWN_ROLE_CONFIDENCE = 0.15
KNOWN_ROLES = frozenset({"ITAdmin", "Sup", "Engineer", "LineWorker", "FieldOps", "Other"})


class IdentityTrustModel(BaseTrustModel):
    """Evaluates subject identity trustworthiness via state machine and subjective logic."""

    model_name: str = "m1_identity"
    STRING_COLUMNS = ("subject_role_tier", "action_canonical")
    BOOL_COLUMNS = ("subject_ldap_active", "session_user_mismatch")
    INT_COLUMNS = ("ldap_absent_streak",)
    MISSING = {"ldap_absent_streak": 0, "session_user_mismatch": False, "subject_ldap_active": True}

    def __init__(self) -> None:
        self.role_mismatch_rate: dict[str, float] = {}
        self.global_mismatch_rate: float = 0.0

    def fit(self, train_data: pd.DataFrame) -> IdentityTrustModel:
        """Fit per-role `session_user_mismatch` priors from the training split (normal events)."""
        normal = train_data[normal_event_mask(train_data)]
        rates = normal.groupby("subject_role_tier", observed=True)["session_user_mismatch"].mean()
        self.role_mismatch_rate = {str(k): float(v) for k, v in rates.items()}
        self.global_mismatch_rate = float(normal["session_user_mismatch"].mean()) if len(normal) else 0.0
        return self

    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        n = len(c["subject_role_tier"])
        role, action = c["subject_role_tier"], c["action_canonical"]
        inactive = ~c["subject_ldap_active"]
        streak = c["ldap_absent_streak"]
        mismatch = c["session_user_mismatch"]
        login_fail = action == "Login_Fail"

        rate = np.array([self.role_mismatch_rate.get(r, self.global_mismatch_rate) for r in role])
        trust = np.full(n, BASE_TRUST)
        trust = np.where(inactive & (streak < DEPARTED_STREAK_GATE), np.minimum(trust, ABSENT_ONE_MONTH_TRUST), trust)
        trust = np.where(mismatch, np.minimum(trust, np.where(rate >= COMMON_MISMATCH_RATE, COMMON_MISMATCH_TRUST, RARE_MISMATCH_TRUST)), trust)
        trust = np.where(login_fail, np.minimum(trust, LOGIN_FAIL_TRUST), trust)
        anomaly = inactive | mismatch | login_fail
        base_conf = np.where(np.isin(role, list(KNOWN_ROLES)), IDLE_CONFIDENCE, UNKNOWN_ROLE_CONFIDENCE)
        confidence = np.where(anomaly, ALERT_CONFIDENCE, base_conf)

        scores = FrameScores(
            trust=trust, confidence=confidence, hard_gate=inactive & (streak >= DEPARTED_STREAK_GATE), reasons=[[] for _ in range(n)]
        )
        scores.add_reason(scores.hard_gate, "m1_hard_gate_departed_account_still_active")
        scores.add_reason(inactive & (streak < DEPARTED_STREAK_GATE), "m1_identity_absent_from_current_ldap_roster")
        scores.add_reason(mismatch, "m1_activity_without_matching_logon_session")
        scores.add_reason(login_fail, "m1_authentication_failure")
        return scores
