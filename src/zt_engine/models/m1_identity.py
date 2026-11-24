"""M1: Subject identity trust model (LDAP status, departure state, and auth reputation)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask

BASE_TRUST = 0.95
BASE_CONFIDENCE = 0.8
ABSENT_ONE_MONTH_TRUST = 0.4  # residual activity in the month right after leaving is common
RARE_MISMATCH_TRUST = 0.3
COMMON_MISMATCH_TRUST = 0.7
COMMON_MISMATCH_RATE = 0.05
LOGIN_FAIL_TRUST = 0.3
DEPARTED_STREAK_GATE = 2  # >= 2 consecutive roster-less months -> departed account still active
UNKNOWN_ROLE_CONFIDENCE = 0.5
KNOWN_ROLES = ("ITAdmin", "Sup", "Engineer", "LineWorker", "FieldOps", "Other")


class IdentityTrustModel(BaseTrustModel):
    """Evaluates subject identity trustworthiness via state machine and subjective logic."""

    model_name: str = "m1_identity"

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

    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        n = len(df)
        role = df["subject_role_tier"].astype(str)
        trust = np.full(n, BASE_TRUST)
        confidence = np.full(n, BASE_CONFIDENCE)
        confidence = np.where(role.isin(KNOWN_ROLES).to_numpy(), confidence, UNKNOWN_ROLE_CONFIDENCE)

        inactive = ~df["subject_ldap_active"].to_numpy(dtype=bool)
        streak = df["ldap_absent_streak"].fillna(0).to_numpy(dtype=int) if "ldap_absent_streak" in df else np.zeros(n, dtype=int)
        trust = np.where(inactive & (streak < DEPARTED_STREAK_GATE), np.minimum(trust, ABSENT_ONE_MONTH_TRUST), trust)

        mismatch = df["session_user_mismatch"].to_numpy(dtype=bool) if "session_user_mismatch" in df else np.zeros(n, dtype=bool)
        rate = role.map(self.role_mismatch_rate).fillna(self.global_mismatch_rate).to_numpy()
        mismatch_trust = np.where(rate >= COMMON_MISMATCH_RATE, COMMON_MISMATCH_TRUST, RARE_MISMATCH_TRUST)
        trust = np.where(mismatch, np.minimum(trust, mismatch_trust), trust)

        login_fail = df["action_canonical"].astype(str).eq("Login_Fail").to_numpy()
        trust = np.where(login_fail, np.minimum(trust, LOGIN_FAIL_TRUST), trust)

        scores = FrameScores(trust=trust, confidence=confidence, hard_gate=inactive & (streak >= DEPARTED_STREAK_GATE), reasons=[[] for _ in range(n)])
        scores.add_reason(scores.hard_gate, "m1_hard_gate_departed_account_still_active")
        scores.add_reason(inactive & (streak < DEPARTED_STREAK_GATE), "m1_identity_absent_from_current_ldap_roster")
        scores.add_reason(mismatch, "m1_activity_without_matching_logon_session")
        scores.add_reason(login_fail, "m1_authentication_failure")
        return scores
