"""M4: Asset sensitivity & access matching model (Role x c1~c3 matrix + 1-hop context)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from zt_engine.schema import RoleTier

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask

ALPHA = 1.0  # Laplace smoothing toward an unseen context
TRUST_REFERENCE = 0.02  # >= 2% of a role's (or user's) events of this kind -> fully trusted
USER_PRIOR_STRENGTH = 300.0
UNSEEN_ACTION_TRUST = 0.6
UNSEEN_ACTION_CONFIDENCE = 0.25
EXFIL_NO_BASELINE_TRUST = 0.3
CROSS_DOMAIN_C1_WRITE_TRUST = 0.2
UNKNOWN_USER_CONFIDENCE = 0.5
# Logon / logoff / device telemetry on a public (c3) asset carries no permission evidence: a fully
# trusted such event is idle and must not dilute the other channels through fusion.
NON_ASSET_ACTIONS = frozenset({"Logon", "Logoff", "Device_Event"})
NON_ASSET_IDLE_CONFIDENCE = 0.25
NON_ASSET_SENSITIVITY = 3
WRITE_ACTIONS = frozenset({"File_Write"})
ADMIN = RoleTier.IT_ADMIN.value


def _context_key(df: pd.DataFrame) -> pd.Series:
    """`role|action|sensitivity|exfil` — the role x sensitivity context cell of each event."""
    return (
        df["subject_role_tier"].astype(str)
        + "|"
        + df["action_canonical"].astype(str)
        + "|"
        + df["asset_sensitivity"].astype(str)
        + "|"
        + df["exfil_channel_flag"].astype(str)
    )


class PermissionMatchModel(BaseTrustModel):
    """Evaluates subject role vs classified asset tier (`c1..c3`) and 1-hop graph context."""

    def __init__(self) -> None:
        self.role_context_counts: dict[str, int] = {}
        self.role_totals: dict[str, int] = {}
        self.n_contexts: int = 1
        self.user_context_counts: dict[tuple[str, str], int] = {}
        self.user_totals: dict[str, int] = {}
        self.actions_by_role: dict[str, set[str]] = {}

    def fit(self, train_data: pd.DataFrame) -> PermissionMatchModel:
        """Fit role-to-asset affinity and per-user 1-hop context profiles on the training split."""
        normal = train_data[normal_event_mask(train_data)].copy()
        normal["ctx"] = _context_key(normal)
        role = normal["subject_role_tier"].astype(str)
        self.role_totals = role.value_counts().to_dict()
        counts = normal.groupby([role, "ctx"], observed=True).size()
        self.role_context_counts = {f"{r}|{c}": int(n) for (r, c), n in counts.items()}
        self.actions_by_role = {r: set() for r in self.role_totals}
        for r, c in counts.index:
            self.actions_by_role[r].add(c.split("|")[1])
        self.n_contexts = max(int(normal["ctx"].nunique()), 1)
        user = normal["subject_id"].astype(str)
        self.user_totals = user.value_counts().to_dict()
        user_counts = normal.groupby([user, "ctx"], observed=True).size()
        self.user_context_counts = {(str(u), str(c)): int(n) for (u, c), n in user_counts.items()}
        return self

    def _role_affinity(self, role: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        total = np.array([self.role_totals.get(r, 0) for r in role], dtype=np.float64)
        count = np.array([self.role_context_counts.get(f"{r}|{c}", 0) for r, c in zip(role, ctx)], dtype=np.float64)
        return (count + ALPHA) / (total + ALPHA * self.n_contexts)

    model_name: str = "m4_permission"
    STRING_COLUMNS = ("subject_role_tier", "action_canonical", "subject_id")
    INT_COLUMNS = ("asset_sensitivity",)
    BOOL_COLUMNS = ("exfil_channel_flag", "cross_domain_flag")
    MISSING = {"asset_sensitivity": 3, "exfil_channel_flag": False, "cross_domain_flag": False}

    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        role, action, user = c["subject_role_tier"], c["action_canonical"], c["subject_id"]
        ctx = np.array([f"{r}|{a}|{s}|{e}" for r, a, s, e in zip(role, action, c["asset_sensitivity"], c["exfil_channel_flag"])], dtype=object)
        seen_role = np.array([r in self.role_totals for r in role])
        seen_action = np.array([a in self.actions_by_role.get(r, set()) for r, a in zip(role, action)])
        p_role = self._role_affinity(role, ctx)
        trust_role = np.clip(p_role / TRUST_REFERENCE, 0.0, 1.0)

        # 1-hop context similarity: share of this context in the user's own train history,
        # shrunk toward the role prior for users with little (or no) training evidence.
        n_user = np.array([self.user_totals.get(u, 0) for u in user], dtype=np.float64)
        c_user = np.array([self.user_context_counts.get((u, k), 0) for u, k in zip(user, ctx)], dtype=np.float64)
        lam = n_user / (n_user + USER_PRIOR_STRENGTH)
        similarity = lam * (c_user / np.maximum(n_user, 1.0)) + (1.0 - lam) * p_role
        trust_hop = np.clip(similarity / TRUST_REFERENCE, 0.0, 1.0)

        trust = np.sqrt(trust_role * trust_hop)  # both must agree the access is routine
        confidence = np.where(n_user > 0, 0.9, UNKNOWN_USER_CONFIDENCE) * np.where(seen_role, 1.0, 0.6)
        trust = np.where(seen_action, trust, UNSEEN_ACTION_TRUST)
        confidence = np.where(seen_action, confidence, UNSEEN_ACTION_CONFIDENCE)

        non_admin = role != ADMIN
        exfil_unseen = (~seen_action) & c["exfil_channel_flag"] & non_admin
        trust = np.where(exfil_unseen, np.minimum(trust, EXFIL_NO_BASELINE_TRUST), trust)
        c1_write_cross = (c["asset_sensitivity"] == 1) & np.isin(action, list(WRITE_ACTIONS)) & c["cross_domain_flag"] & non_admin
        trust = np.where(c1_write_cross, np.minimum(trust, CROSS_DOMAIN_C1_WRITE_TRUST), trust)

        # Idle non-asset event with nothing to say: keep the trust, drop the epistemic confidence.
        idle = (
            np.isin(action, list(NON_ASSET_ACTIONS))
            & (c["asset_sensitivity"] == NON_ASSET_SENSITIVITY)
            & ~c["exfil_channel_flag"]
            & (trust > 0.95)
        )
        confidence = np.where(idle, np.minimum(confidence, NON_ASSET_IDLE_CONFIDENCE), confidence)

        scores = FrameScores(
            trust=trust, confidence=confidence, hard_gate=np.zeros(len(role), dtype=bool), reasons=[[] for _ in range(len(role))],
            extras={"role_affinity": p_role, "one_hop_similarity": similarity},
        )
        scores.add_reason(~seen_action, "m4_no_train_baseline_for_action_class")
        scores.add_reason(exfil_unseen, "m4_exfil_channel_without_role_baseline")
        scores.add_reason(c1_write_cross, "m4_cross_domain_c1_write")
        scores.add_reason(seen_action & (trust_role < 0.5), "m4_rare_role_asset_combination")
        scores.add_reason(seen_action & (trust_hop < 0.5) & (n_user > 0), "m4_outside_user_1hop_context")
        return scores
