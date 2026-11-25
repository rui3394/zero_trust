"""SPEDIA (`logs_SPEDIA.csv`) adapter with strict host anonymization and dual-protocol labels."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from zt_engine.schema import (
    FORBIDDEN_CHEAT_KEYWORDS,
    ActionCanonical,
    AssetSensitivity,
    RoleTier,
)

_UID_RE = re.compile(r"\(uid=\d+\)")
INTERNAL_MAIL_DOMAIN = "dtaa.com"
ANON_SALT = "spedia_host_anon_v1"

# Host partitions used ONLY as runtime topology. The `atacante` prefix is never turned into a
# domain (that would hand the model the answer): attacker machines map to `SPEDIA_Unlabeled`.
_PARTITION_DOMAIN = {
    "servidor-interno": "SPEDIA_InternalServer",
    "host-accesible": "SPEDIA_AccessibleHost",
}
UNLABELED_DOMAIN = "SPEDIA_Unlabeled"

# Evaluation-only targets (never model inputs).
HIGH_RISK_COMMANDS = frozenset({"nc", "john", "ssh", "ftp", "msfconsole", "nmap"})
EXFIL_COMMANDS = frozenset({"nc", "scp", "ftp", "sftp"})
SYSTEM_PATH_PREFIXES = ("/etc/", "/boot/", "/usr/bin/", "/usr/sbin/")
SYSTEM_PATH_TOKENS = ("auth.db", "flag.txt")

_ACTION_MAP = {
    "Login": ActionCanonical.LOGON.value,
    "Logoff": ActionCanonical.LOGOFF.value,
    "Login Failed": ActionCanonical.LOGIN_FAIL.value,
    "Multiple failed logins": ActionCanonical.LOGIN_FAIL.value,
    "File accessed": ActionCanonical.FILE_READ.value,
    "File modified": ActionCanonical.FILE_WRITE.value,
    "File added": ActionCanonical.FILE_WRITE.value,
    "File deleted": ActionCanonical.FILE_WRITE.value,
    "Command executed": ActionCanonical.CMD_EXEC.value,
    "URL accedida": ActionCanonical.NET_ACCESS.value,
    "Email sent": ActionCanonical.NET_ACCESS.value,
    "Connect": ActionCanonical.DEVICE_EVENT.value,
    "Disconnect": ActionCanonical.DEVICE_EVENT.value,
}


def normalize_user(raw: object, host_anon: str) -> str:
    """Strip `(uid=...)` variants; blanks are filled from the host context, never from log text."""
    if not isinstance(raw, str) or not raw.strip():
        return f"unknown_{host_anon}"
    return _UID_RE.sub("", raw.strip())


def map_role_tier_spedia(user: str) -> str:
    if user == "root":
        return RoleTier.IT_ADMIN.value
    if user == "ubuntu":
        return RoleTier.FIELD_OPS.value  # "Ops"
    if user.startswith("unknown_") or user in {"wazuh", "gdm", "impresora", "humbeMar"}:
        return RoleTier.OTHER.value
    return RoleTier.ENGINEER.value


def _site_domain(url: str) -> str:
    return url.split("/")[2].split(":")[0].lower() if url.count("/") >= 2 else "na"


REDACTED_CHEAT_ASSET = "redacted:cheat_token"


def _scrub_cheat_tokens(label: str) -> str:
    """Collapse any asset label that carries a forbidden dataset-specific keyword."""
    low = str(label).lower()
    return REDACTED_CHEAT_ASSET if any(keyword in low for keyword in FORBIDDEN_CHEAT_KEYWORDS) else str(label)


def _mail_domain(recipients: str) -> str:
    first = recipients.split(";")[0].strip().lower()
    return first.rsplit("@", 1)[-1] if "@" in first else "na"


def _path_cluster(path: str) -> str:
    parts = path.replace("\\", "/").split("/")
    depth = 4 if parts[:2] == ["", "home"] else 3
    return "/".join(parts[:depth])


def is_system_path(path: str) -> bool:
    p = path.replace("\\", "/")
    return p.startswith(SYSTEM_PATH_PREFIXES) or any(tok in p for tok in SYSTEM_PATH_TOKENS)


def path_sensitivity(path: str) -> int:
    p = path.replace("\\", "/")
    if p.startswith("/etc/") or "auth.db" in p or "flag.txt" in p:
        return AssetSensitivity.C1_HIGH
    if p.startswith(("/var/www/", "/home/", "/boot/", "/usr/")):
        return AssetSensitivity.C2_MEDIUM
    return AssetSensitivity.C3_LOW


def anonymize_hosts(agent_names: list[str], *, seed: int = 42) -> dict[str, str]:
    """Map raw `Agent_name` -> semantic-free `SPEDIA_Hxxx`.

    Numbers follow a shuffled salted hash, so their ordering carries no information about
    `atacante` / `_simulation` / partition prefixes.
    """
    keyed = {name: hashlib.sha1(f"{ANON_SALT}{seed}:{name}".encode()).hexdigest() for name in agent_names}
    ordered = [name for _, name in sorted((digest, name) for name, digest in keyed.items())]
    return {name: f"SPEDIA_H{i + 1:03d}" for i, name in enumerate(ordered)}


def causal_home_domain_differs(subject: pd.Series, domain: pd.Series) -> np.ndarray:
    """True when the event's domain is not the subject's dominant domain among *earlier* events.

    Rows must already be in chronological order. For every event the per-domain counts of the
    subject's strict history (current row excluded) are compared; the current domain wins ties,
    and the first event of a subject (no history) never counts as cross-domain.
    """
    subject = subject.astype(str).to_numpy()
    domain = domain.astype(str).to_numpy()
    domains, dom_codes = np.unique(domain, return_inverse=True)
    # For every event and every domain: how many earlier events the subject had in that domain
    # (running sum of the per-domain indicator, minus the current row itself).
    rows = np.arange(len(subject))
    wide = np.zeros((len(subject), len(domains)), dtype=np.float64)
    for code in range(len(domains)):
        indicator = pd.Series((dom_codes == code).astype(np.float64))
        wide[:, code] = indicator.groupby(subject, sort=False).cumsum().to_numpy() - (dom_codes == code)
    # The current domain wins exact ties (it gets a half count more than its true history).
    wide[rows, dom_codes] += 0.5
    history = wide.sum(axis=1)  # earlier events of the subject across all domains (ties add up to 0.5)
    home = wide.argmax(axis=1)
    return (history > 0) & (dom_codes != home)


def _parse_timestamp(values: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(values, format="%Y-%m-%d %H:%M:%S.%f")
    except ValueError:
        return pd.to_datetime(values)


def transform_spedia_to_canonical(spedia_csv: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map SPEDIA logs into canonical 12 fields plus `eval_*` evaluation-only metadata.

    Returns the canonical frame and the eval-only host anonymization map (never a feature).
    """
    raw = pd.read_csv(spedia_csv, dtype=str, keep_default_na=False)
    hosts = anonymize_hosts(raw["Agent_name"].tolist())
    host_anon = raw["Agent_name"].map(hosts)
    domain = raw["Agent_name"].str.split("_").str[0].map(_PARTITION_DOMAIN).fillna(UNLABELED_DOMAIN)

    user = pd.Series([normalize_user(u, h) for u, h in zip(raw["User"], host_anon)], dtype=str)
    out = pd.DataFrame(
        {
            "timestamp": _parse_timestamp(raw["Timestamp"]).dt.floor("s"),
            "subject_id": user,
            "subject_role_tier": user.map(map_role_tier_spedia),
            "subject_domain": domain,
            "host_id": host_anon,
            "source_type": "spedia",
        }
    )
    activity, action = raw["Activity"], raw["Action"]
    path, url, to, command = raw["Path"], raw["Url"], raw["To"], raw["Command"]
    has_path, has_url, has_mail = path.ne(""), url.ne(""), to.ne("")

    asset = np.full(len(out), "misc", dtype=object)
    cert_file = activity.eq("file") & ~has_path
    asset[cert_file] = "file:" + raw.loc[cert_file, "Filename"].str.rsplit(".", n=1).str[-1].str.lower()
    asset[has_path] = "path:" + path[has_path].map(_path_cluster)
    asset[has_url] = "url:" + url[has_url].map(_site_domain)
    asset[has_mail] = "mail:" + to[has_mail].map(_mail_domain)
    asset[activity.eq("command")] = "cmd:" + command[activity.eq("command")].str.lower()
    asset[activity.eq("device")] = "device_mount"
    asset[activity.eq("session")] = "auth_session"
    # Dataset-specific answer tokens (the CERT scenario keywords) must not survive anywhere in
    # the canonical layer, not even as a visited-site name: they collapse into one neutral cluster.
    asset = np.array([_scrub_cheat_tokens(label) for label in asset], dtype=object)
    out["asset_id"] = asset
    out["action_canonical"] = action.map(_ACTION_MAP)

    sens = np.full(len(out), AssetSensitivity.C3_LOW, dtype=np.int64)
    sens[cert_file] = AssetSensitivity.C2_MEDIUM
    sens[has_url] = AssetSensitivity.C3_LOW
    sens[has_mail] = AssetSensitivity.C2_MEDIUM
    sens[has_path] = path[has_path].map(path_sensitivity).astype(np.int64)
    out["asset_sensitivity"] = sens.astype("int8")

    recipients = (to + ";" + raw["Cc"] + ";" + raw["Bcc"]).str.lower()
    external_mail = has_mail & recipients.str.extractall(r"@([a-z0-9.\-]+)")[0].ne(INTERNAL_MAIL_DOMAIN).groupby(level=0).any()
    external_mail = external_mail.reindex(raw.index, fill_value=False)
    attachments = pd.to_numeric(raw["Attachments"], errors="coerce").fillna(0)
    out["exfil_channel_flag"] = (
        command.str.lower().isin(EXFIL_COMMANDS) | external_mail | (attachments > 0)
    ).to_numpy()

    # ---- Evaluation-only labels (dual protocol) -------------------------------------------
    is_simulation = raw["Agent_name"].str.contains("_simulation").to_numpy()
    is_attacker = raw["Agent_name"].str.startswith("atacante").to_numpy()
    level = pd.to_numeric(raw["Level"].replace("", np.nan), errors="coerce").fillna(-1).to_numpy()
    high_risk_cmd = command.str.lower().isin(HIGH_RISK_COMMANDS).to_numpy()
    system_tamper = (has_path & path.map(is_system_path)).to_numpy()
    out["eval_is_simulation"] = is_simulation
    out["eval_is_attacker_host"] = is_attacker
    out["eval_wazuh_level"] = level.astype("int8")
    out["eval_is_high_risk_cmd"] = high_risk_cmd
    out["eval_is_system_tamper"] = system_tamper
    out["eval_high_conf_malicious"] = is_attacker | (
        ~is_simulation & (level >= 7) & (high_risk_cmd | system_tamper)
    )
    out["eval_all_alert_ge7"] = level >= 7

    # ---- Device channel (M2 only) -----------------------------------------------------------
    # Smoothed normalization of the Wazuh level: 3 -> 0.1 ... 12 -> 1.0, no alert -> 0.0.
    out["device_alert_level"] = np.clip((level - 2.0) / 10.0, 0.0, 1.0).astype("float32")
    out["usb_mounted"] = action.eq("Connect").to_numpy()
    out["subject_supervisor_id"] = ""
    out["subject_ldap_active"] = True

    # ---- Causal cross-domain flag -----------------------------------------------------------
    # The system-path marker travels *with* the rows: it is attached before the chronological
    # sort and dropped again, so it can never be applied to unrelated (pre-sort) row positions.
    out["_system_asset"] = (has_path & path.map(is_system_path)).to_numpy()
    out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
    left_home = causal_home_domain_differs(out["subject_id"], out["subject_domain"])
    non_admin = out["subject_role_tier"].ne(RoleTier.IT_ADMIN.value).to_numpy()
    out["cross_domain_flag"] = left_home | (out.pop("_system_asset").to_numpy() & non_admin)

    out["is_own_host"] = pd.array([pd.NA] * len(out), dtype="boolean")
    return out, hosts
