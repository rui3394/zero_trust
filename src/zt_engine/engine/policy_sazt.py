"""SA-ZT consequence-aware and sensitivity-driven zero-trust policy engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from zt_engine.engine.fusion import FusedTrustResult
from zt_engine.engine.mock_pep import DecisionAction
from zt_engine.schema import AssetSensitivity, RoleTier

DEFAULT_BLOCK_TRUST = 0.60
DEFAULT_STEP_UP_TRUST = 0.80
DEFAULT_MASK_TRUST = 0.90
LINE_WORKER = RoleTier.LINE_WORKER.value


class SAZTPolicyEngine:
    """Maps fused trust, asset sensitivity (`c1..c3`), and physical safety domain to PEP actions."""

    def __init__(
        self,
        *,
        block_trust: float = DEFAULT_BLOCK_TRUST,
        step_up_trust: float = DEFAULT_STEP_UP_TRUST,
        mask_trust: float = DEFAULT_MASK_TRUST,
        own_host_readonly_step_up: bool = True,
        inactive_offhours_usb_no_step_up: bool = True,
    ) -> None:
        # SA-ZT consequence guard. It knows nothing about asset names: a read-only access on the
        # subject's own terminal with no export channel attached cannot move data anywhere, so
        # a score-driven block is answered with step-up authentication instead of a session kill.
        # Exception (`inactive_offhours_usb_no_step_up`): an account that is not on the LDAP
        # roster, working outside working hours with removable media attached, can move data
        # even with a read-only request, so it is not exempted.
        self.own_host_readonly_step_up = bool(own_host_readonly_step_up)
        self.inactive_offhours_usb_no_step_up = bool(inactive_offhours_usb_no_step_up)
        self.block_trust = float(block_trust)
        self.step_up_trust = float(step_up_trust)
        self.mask_trust = float(mask_trust)

    @staticmethod
    def _production_monitor(event: dict[str, Any]) -> bool:
        """Line operator reading non-c1 process data on the own fixed HMI: never hard-stop the line."""
        return (
            event.get("subject_role_tier") == LINE_WORKER
            and int(event.get("host_class", 0) or 0) == 1
            and event.get("action_canonical") == "File_Read"
            and int(event.get("asset_sensitivity", AssetSensitivity.C3_LOW) or 3) != AssetSensitivity.C1_HIGH
        )

    @staticmethod
    def _inactive_offhours_usb(event: dict[str, Any]) -> bool:
        """A roster-less account with removable media attached outside working hours.

        A missing column means the safe default (on the roster / working hours / no media).
        """
        return (
            not bool(event.get("subject_ldap_active", True))
            and bool(event.get("is_off_hours", False))
            and bool(event.get("usb_mounted", False))
        )

    @staticmethod
    def _own_host_readonly_no_export(event: dict[str, Any], *, strict: bool = True) -> bool:
        """Read-only access on the own terminal (`host_class == 1`) with no export channel.

        Such a request has no data-loss consequence of its own, so a score-driven block is
        softened to step-up authentication. Writes, exports, other hosts and every hard-gated
        request keep their normal handling; with `strict`, so does an inactive off-hours USB
        session. The rule looks at no asset name.
        """
        return (
            int(event.get("host_class", 0) or 0) == 1
            and event.get("action_canonical") == "File_Read"
            and not bool(event.get("exfil_channel_flag", False))
            and not (strict and SAZTPolicyEngine._inactive_offhours_usb(event))
        )

    def evaluate(
        self,
        fused: FusedTrustResult,
        event: dict[str, Any],
        *,
        engine_timeout: bool = False,
    ) -> DecisionAction:
        """Compute policy action (strict Fail-Close for c1/admin; safe fallback for c3 prod-line)."""
        sensitivity = int(event.get("asset_sensitivity", AssetSensitivity.C3_LOW) or AssetSensitivity.C3_LOW)
        if engine_timeout:
            # T01 timed out: c1 data and privileged operations fail closed; only the own-host,
            # non-c1 read-only monitoring of line operators degrades to the local whitelist.
            if self._production_monitor(event):
                return DecisionAction.ALLOW
            if sensitivity == AssetSensitivity.C1_HIGH or event.get("subject_role_tier") == RoleTier.IT_ADMIN.value:
                return DecisionAction.BLOCK
            return DecisionAction.STEP_UP_AUTH
        if fused.hard_gated:
            return DecisionAction.BLOCK
        if fused.trust_score < self.block_trust:
            if self._production_monitor(event):
                return DecisionAction.STEP_UP_AUTH
            if self.own_host_readonly_step_up and self._own_host_readonly_no_export(
                event, strict=getattr(self, "inactive_offhours_usb_no_step_up", True)
            ):
                return DecisionAction.STEP_UP_AUTH
            return DecisionAction.BLOCK
        if sensitivity == AssetSensitivity.C1_HIGH and fused.trust_score < self.mask_trust:
            return DecisionAction.MASK
        if fused.trust_score < self.step_up_trust:
            return DecisionAction.STEP_UP_AUTH
        return DecisionAction.ALLOW

    def evaluate_frame(self, df: pd.DataFrame, trust: np.ndarray, hard_gated: np.ndarray) -> np.ndarray:
        """Vectorized `evaluate` without engine timeouts (returns `DecisionAction` per row)."""
        trust = np.asarray(trust, dtype=np.float64)
        hard = np.asarray(hard_gated, dtype=bool)  # a hard gate always denies, whatever the role
        role = df["subject_role_tier"].astype(str).to_numpy()
        action = df["action_canonical"].astype(str).to_numpy()
        sensitivity = df["asset_sensitivity"].fillna(3).to_numpy(dtype=int)
        host_class = df["host_class"].fillna(0).to_numpy(dtype=int)
        monitor = (
            (role == LINE_WORKER)
            & (host_class == 1)
            & (action == "File_Read")
            & (sensitivity != AssetSensitivity.C1_HIGH)
        )
        # The guard never overrides a hard gate, so it only applies to score-driven blocks. Missing
        # context columns mean the safe default, as in `evaluate`: on the roster / working hours /
        # no removable media.
        n = len(df)
        strict = bool(getattr(self, "inactive_offhours_usb_no_step_up", True))

        def flag(column: str, default: bool = False) -> np.ndarray:
            return df[column].to_numpy(dtype=bool) if column in df else np.full(n, default, dtype=bool)

        inactive_usb = strict & ~flag("subject_ldap_active", True) & flag("is_off_hours") & flag("usb_mounted")
        readonly = (
            (host_class == 1)
            & (action == "File_Read")
            & ~df["exfil_channel_flag"].to_numpy(dtype=bool)
            & ~inactive_usb
        ) if self.own_host_readonly_step_up else np.zeros(n, dtype=bool)
        low = ~hard & (trust < self.block_trust)
        guarded = low & (monitor | readonly)
        step_up = ~hard & ~low & (trust < self.step_up_trust)
        mask_c1 = ~hard & ~low & (sensitivity == AssetSensitivity.C1_HIGH) & (trust < self.mask_trust)
        code = np.select([hard | (low & ~guarded), guarded, mask_c1, step_up], [1, 2, 3, 4], default=0)
        # Indexing (not item assignment) keeps the Enum members: numpy would silently store a
        # `str` subclass such as DecisionAction as plain text.
        return np.array([DecisionAction.ALLOW, DecisionAction.BLOCK, DecisionAction.STEP_UP_AUTH, DecisionAction.MASK, DecisionAction.STEP_UP_AUTH], dtype=object)[code]
