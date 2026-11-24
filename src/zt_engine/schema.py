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


def find_leaking_columns(
    feature_columns: Iterable[str], *, allow_device_alert_level: bool = False
) -> list[str]:
    """Return any column names violating the T01 anti-leakage / zero-cheat whitelist."""
    violations: list[str] = []
    forbidden_lower = {
        "atacante",
        "_simulation",
        "description",
        "content",
        "level",
    }
    for col in feature_columns:
        low = col.lower()
        if low.startswith(EVAL_PREFIX):
            violations.append(col)
        elif not allow_device_alert_level and low == "device_alert_level":
            violations.append(col)
        elif any(tok in low for tok in ("atacante", "_simulation")):
            violations.append(col)
        elif low in forbidden_lower:
            violations.append(col)
        elif any(kw in low for kw in FORBIDDEN_CHEAT_KEYWORDS):
            violations.append(col)
    return violations
