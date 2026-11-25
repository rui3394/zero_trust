"""Non-compensatory hard gates: identity invalid, explicit no-permission, privileged domain abuse."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from zt_engine.models.base import FrameScores
from zt_engine.schema import RoleTier

GATE_DEPARTED = "GATE_DEPARTED_ACCOUNT_ACTIVE"
GATE_CRITICAL_DEVICE = "GATE_CRITICAL_DEVICE_ALERT"
GATE_FOREIGN_HOST = "GATE_FOREIGN_DEDICATED_HOST_DATA_ACCESS"
GATE_ADMIN_SUP_HOST = "GATE_PRIVILEGED_SUPERVISOR_HOST_WRITE_OFFHOURS"
GATE_ADMIN_C1_EXPORT = "GATE_ITADMIN_C1_EXPORT_OFFHOURS"

ALL_HARD_GATES: tuple[str, ...] = (
    GATE_DEPARTED,
    GATE_CRITICAL_DEVICE,
    GATE_FOREIGN_HOST,
    GATE_ADMIN_SUP_HOST,
    GATE_ADMIN_C1_EXPORT,
)
GATE_DESCRIPTIONS: dict[str, str] = {
    GATE_DEPARTED: "M1: account absent from the LDAP roster for >= 2 consecutive months but still active",
    GATE_CRITICAL_DEVICE: "M2: max-severity device alert (Wazuh level 12) on the source terminal",
    GATE_FOREIGN_HOST: "M4: non-admin touching files / removable media on another user's dedicated host",
    GATE_ADMIN_SUP_HOST: "M4: administrator writing to or mounting media on the supervisor's dedicated host off-hours",
    GATE_ADMIN_C1_EXPORT: "M4: administrator exporting c1 (top-secret) data off-hours without a ticket",
}
NO_GATE = ""
DATA_ACTIONS = frozenset({"File_Read", "File_Write", "Device_Event"})
WRITE_OR_MOUNT = frozenset({"File_Write", "Device_Event"})
ADMIN = RoleTier.IT_ADMIN.value
LINE_WORKER = RoleTier.LINE_WORKER.value


@dataclass
class HardGateReport:
    """Which gates fired, why, and which were switched off after validation."""

    mask: np.ndarray
    reason: np.ndarray  # object array of gate names ("" = not gated)
    enabled: list[str] = field(default_factory=list)
    disabled: dict[str, float] = field(default_factory=dict)


def _str(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].astype(str).to_numpy() if col in df else np.array([""] * len(df), dtype=object)


def compute_hard_gates(
    df: pd.DataFrame,
    frame_scores: dict[str, FrameScores],
    *,
    enabled: tuple[str, ...] | list[str] = ALL_HARD_GATES,
) -> HardGateReport:
    """OR of every enabled gate. A gated event is denied regardless of the other models' scores."""
    n = len(df)
    reason = np.full(n, NO_GATE, dtype=object)
    enabled = tuple(enabled)
    role, action = _str(df, "subject_role_tier"), _str(df, "action_canonical")
    admin = role == ADMIN
    non_admin = role != ADMIN
    host_class = df["host_class"].fillna(0).to_numpy(dtype=int)
    off_hours = df["is_off_hours"].to_numpy(dtype=bool) if "is_off_hours" in df else np.zeros(n, dtype=bool)
    sup_host = df["is_sup_host"].to_numpy(dtype=bool) if "is_sup_host" in df else np.zeros(n, dtype=bool)
    data_action = np.isin(action, list(DATA_ACTIONS))
    write_or_mount = np.isin(action, list(WRITE_OR_MOUNT))

    def apply(name: str, mask: np.ndarray) -> None:
        if name in enabled:
            reason[mask] = name

    # Applied in increasing specificity: when two rules overlap, the more specific one names
    # the gate (e.g. "supervisor's host" over the generic "c1 export off-hours").
    n = len(df)

    def model_gate(name: str) -> np.ndarray:
        # A model that is not part of the run (e.g. M2 in the zero-Wazuh ablation) gates nothing.
        score = frame_scores.get(name)
        return np.asarray(score.hard_gate, dtype=bool) if score is not None else np.zeros(n, dtype=bool)

    apply(GATE_DEPARTED, model_gate("m1_identity"))
    apply(GATE_CRITICAL_DEVICE, model_gate("m2_device"))
    apply(GATE_FOREIGN_HOST, non_admin & (host_class == 3) & data_action)
    apply(GATE_ADMIN_C1_EXPORT, admin & (df["asset_sensitivity"].to_numpy() == 1) & write_or_mount & off_hours)
    apply(GATE_ADMIN_SUP_HOST, admin & sup_host & write_or_mount & off_hours)
    return HardGateReport(mask=reason != NO_GATE, reason=reason, enabled=list(enabled))
