"""Canonical schema, role/asset enums, and anti-leakage guardrails for T01."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Iterable

# 12 canonical event fields shared across CERT r5.2 and SPEDIA
CANONICAL_FIELDS: tuple[str, ...] = (
    "timestamp",
    "subject_id",
    "subject_role_tier",
    "subject_domain",
    "host_id",
    "is_own_host",
    "asset_id",
    "asset_sensitivity",
    "action_canonical",
    "exfil_channel_flag",
    "device_alert_level",
    "cross_domain_flag",
)

# 6 graph-derived context features populated strictly after train-only fitting
GRAPH_CONTEXT_FIELDS: tuple[str, ...] = (
    "is_sup_host",
    "host_owner_known",
    "subject_tree_depth",
    "hour_of_day",
    "is_off_hours",
    "recent_cross_host_count",
)

# Evaluation / ground-truth columns must start with this prefix and never enter model features
EVAL_PREFIX: str = "eval_"

# Insider scenarios the evaluation enumerates. CERT r5.2 ships 1-4, r6.2 adds 5 (a release without a
# scenario simply has no answer file, so it is never reported). Never spell this range out again.
CERT_SCENARIOS: tuple[int, ...] = (1, 2, 3, 4, 5)

# Cheat keywords found in CERT r5.2 URLs/subjects that are prohibited in the main pipeline
FORBIDDEN_CHEAT_KEYWORDS: tuple[str, ...] = (
    "wikileaks",
    "dropbox",
    "jobhuntersbible",
    "key-logging",
    "keylogger",
    "jobs",
)

# Raw/leaking columns or metadata tokens prohibited from M3 behavior & fusion inputs
FORBIDDEN_LEAK_COLUMNS: tuple[str, ...] = (
    "atacante",
    "_simulation",
    "Description",
    "content",
    "eval_*",
    "Level",
)


class ActionCanonical(str, Enum):
    """Unified 8-class action taxonomy aligned across CERT r5.2 and SPEDIA."""

    LOGON = "Logon"
    LOGOFF = "Logoff"
    LOGIN_FAIL = "Login_Fail"
    FILE_READ = "File_Read"
    FILE_WRITE = "File_Write"
    CMD_EXEC = "Cmd_Exec"
    NET_ACCESS = "Net_Access"
    DEVICE_EVENT = "Device_Event"  # Covers Device_Conn / Device_Disc; mount state tracked in context


class RoleTier(str, Enum):
    """Unified monitored-subject privilege/role tiers."""

    IT_ADMIN = "ITAdmin"
    SUP = "Sup"
    ENGINEER = "Engineer"
    LINE_WORKER = "LineWorker"
    FIELD_OPS = "FieldOps"
    OTHER = "Other"


class AssetSensitivity(IntEnum):
    """Industrial classified data sensitivity levels (c1 highest -> c3 lowest)."""

    C1_HIGH = 1
    C2_MEDIUM = 2
    C3_LOW = 3


@dataclass(frozen=True)
class CanonicalEventSpec:
    """Declarative feature boundary specification for anti-leakage checks."""

    canonical_fields: tuple[str, ...] = CANONICAL_FIELDS
    graph_context_fields: tuple[str, ...] = GRAPH_CONTEXT_FIELDS
    eval_prefix: str = EVAL_PREFIX


# Columns M3 (behavior) may read. `device_alert_level` is deliberately absent: the Wazuh level
# channel belongs to M2 alone. Identity columns (subject_id / host_id) are not model inputs either.
M3_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "subject_role_tier",
    "subject_domain",
    "action_canonical",
    "asset_sensitivity",
    "host_class",
    "asset_cluster",
)
M3_NUMERIC_COLUMNS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "is_off_hours",
    "is_weekend",
    "exfil_channel_flag",
    "cross_domain_flag",
    "log_time_gap",
    "recent_cross_host_count",
)
M3_FEATURE_COLUMNS: tuple[str, ...] = M3_CATEGORICAL_COLUMNS + M3_NUMERIC_COLUMNS

# Columns read by M1 / M2 / M4 / M5 and the fusion layer (identity, device, permission, context).
SUPPORT_MODEL_INPUT_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        M3_FEATURE_COLUMNS
        + (
            "device_alert_level",  # M2 only
            "subject_ldap_active",
            "ldap_absent_streak",
            "session_user_mismatch",
            "is_sup_host",
            "host_owner_known",
            "recent_usb_count_24h",
            "recent_usb_count_7d",
        )
    )
)


def assert_no_leakage(feature_columns: Iterable[str], *, allow_device_alert_level: bool = False) -> None:
    """Raise `ValueError` if any column violates the anti-leakage whitelist."""
    violations = find_leaking_columns(feature_columns, allow_device_alert_level=allow_device_alert_level)
    if violations:
        raise ValueError(f"leaking / cheat columns are not allowed as model inputs: {violations}")


def find_leaking_columns(
    feature_columns: Iterable[str], *, allow_device_alert_level: bool = False
) -> list[str]:
    """Return any column names violating the T01 anti-leakage / zero-cheat whitelist.

    Matching is on lower-cased names: `eval_` anywhere, the raw `Level` column, the raw Wazuh
    level under any spelling, SPEDIA metadata tokens, and every cheat keyword as a substring.
    """
    violations: list[str] = []
    forbidden_exact = {"description", "content", "level"}
    forbidden_tokens = ("atacante", "_simulation", "wazuh_level", *FORBIDDEN_CHEAT_KEYWORDS)
    for col in feature_columns:
        low = col.lower()
        if EVAL_PREFIX in low:
            violations.append(col)
        elif not allow_device_alert_level and low == "device_alert_level":
            violations.append(col)
        elif low in forbidden_exact or any(tok in low for tok in forbidden_tokens):
            violations.append(col)
    return violations
