"""Non-compensatory hard gates: identity invalid, explicit no-permission, privileged domain abuse."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from zt_engine.models.base import FrameScores
from zt_engine.schema import RoleTier

GATE_DEPARTED = "GATE_DEPARTED_ACCOUNT_ACTIVE"
GATE_CRITICAL_DEVICE = "GATE_CRITICAL_DEVICE_ALERT"
GATE_EXTREME_USB_SURGE = "GATE_EXTREME_USB_RATE_SURGE"
GATE_FOREIGN_HOST = "GATE_FOREIGN_DEDICATED_HOST_DATA_ACCESS"
GATE_ADMIN_SUP_HOST = "GATE_PRIVILEGED_SUPERVISOR_HOST_WRITE_OFFHOURS"
GATE_ADMIN_C1_EXPORT = "GATE_ITADMIN_C1_EXPORT_OFFHOURS"

ALL_HARD_GATES: tuple[str, ...] = (
    GATE_DEPARTED,
    GATE_CRITICAL_DEVICE,
    GATE_EXTREME_USB_SURGE,
    GATE_FOREIGN_HOST,
    GATE_ADMIN_SUP_HOST,
    GATE_ADMIN_C1_EXPORT,
)
STATISTICAL_HARD_GATES: frozenset[str] = frozenset({GATE_EXTREME_USB_SURGE})
STRICT_STRUCTURAL_VAL_RATE: float = 5e-5


def gate_rank_tier(
    reasons: np.ndarray,
    gate_val_rates: Mapping[str, float] | None = None,
    *,
    strict_val_rate: float = STRICT_STRUCTURAL_VAL_RATE,
) -> np.ndarray:
    """Two-tier unsupervised ranking offset for hard gates (0 = ungated, 1 = statistical, 2 = structural).

    Uses *only* each gate's benign validation firing rate (zero attack labels): strict structural
    policy violations (`benign_val_rate <= 5e-5`, e.g., foreign dedicated host data access) rank in
    tier 2 (`[2, 3]`), while statistical surge gates (`~3e-4` benign val rate) rank in tier 1
    (`[1, 2]`), above ungated scores (`[0, 1]`) without displacing near-100%-pure structural hits.
    """
    tiers = np.zeros(len(reasons), dtype=np.float64)
    rates = gate_val_rates or {}
    for gate in ALL_HARD_GATES:
        hit = reasons == gate
        if not np.any(hit):
            continue
        if gate in rates:
            is_strict = float(rates[gate]) <= strict_val_rate
        else:
            is_strict = gate not in STATISTICAL_HARD_GATES
        tiers[hit] = 2.0 if is_strict else 1.0
    return tiers
GATE_DESCRIPTIONS: dict[str, str] = {
    GATE_DEPARTED: "M1: account absent from the LDAP roster for >= 2 consecutive months but still active",
    GATE_CRITICAL_DEVICE: "M2: max-severity device alert (Wazuh level 12) on the source terminal",
    GATE_EXTREME_USB_SURGE: "M2: 7-day removable-media mounts exceed personal train peak by >=10% and >=3 sigma",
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

    def model_extra(name: str, key: str) -> np.ndarray:
        score = frame_scores.get(name)
        if score is None or key not in score.extras:
            return np.zeros(n, dtype=bool)
        return np.asarray(score.extras[key], dtype=bool)

    apply(GATE_DEPARTED, model_gate("m1_identity"))
    apply(GATE_CRITICAL_DEVICE, model_gate("m2_device"))
    apply(GATE_EXTREME_USB_SURGE, model_extra("m2_device", "extreme_usb_surge"))
    apply(GATE_FOREIGN_HOST, non_admin & (host_class == 3) & data_action)
    apply(GATE_ADMIN_C1_EXPORT, admin & (df["asset_sensitivity"].to_numpy() == 1) & write_or_mount & off_hours)
    apply(GATE_ADMIN_SUP_HOST, admin & sup_host & write_or_mount & off_hours)
    return HardGateReport(mask=reason != NO_GATE, reason=reason, enabled=list(enabled))


def hard_gate_for_row(event: Mapping[str, Any], model_gates: Mapping[str, bool], *, enabled: tuple[str, ...] | list[str] = ALL_HARD_GATES) -> str:
    """`compute_hard_gates` for one request given as a plain mapping (online fast path).

    Same rules, same order, same precedence as the vectorized function; `test_anti_leakage`
    asserts the two agree row by row.
    """
    enabled = tuple(enabled)

    def text(key: str) -> str:
        return str(event.get(key, "") or "")

    role, action = text("subject_role_tier"), text("action_canonical")
    admin = role == ADMIN
    host_class = int(event.get("host_class", 0) or 0)
    off_hours = bool(event.get("is_off_hours", False))
    data_action = action in DATA_ACTIONS
    write_or_mount = action in WRITE_OR_MOUNT
    reason = NO_GATE
    if GATE_DEPARTED in enabled and model_gates.get("m1_identity", False):
        reason = GATE_DEPARTED
    if GATE_CRITICAL_DEVICE in enabled and model_gates.get("m2_device", False):
        reason = GATE_CRITICAL_DEVICE
    if GATE_EXTREME_USB_SURGE in enabled and model_gates.get("m2_usb_surge", False):
        reason = GATE_EXTREME_USB_SURGE
    if GATE_FOREIGN_HOST in enabled and not admin and host_class == 3 and data_action:
        reason = GATE_FOREIGN_HOST
    if GATE_ADMIN_C1_EXPORT in enabled and admin and int(event.get("asset_sensitivity", 0) or 0) == 1 and write_or_mount and off_hours:
        reason = GATE_ADMIN_C1_EXPORT
    if GATE_ADMIN_SUP_HOST in enabled and admin and bool(event.get("is_sup_host", False)) and write_or_mount and off_hours:
        reason = GATE_ADMIN_SUP_HOST
    return reason
