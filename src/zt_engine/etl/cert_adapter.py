"""CERT r5.2 / r6.2 streaming adapter with point-in-time LDAP join and stratified MVP sampling."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from zt_engine.schema import ActionCanonical, AssetSensitivity, RoleTier

CERT_DATE_FORMAT = "%m/%d/%Y %H:%M:%S"
CERT_DATASET_TAG = "5.2"
CERT_SCENARIOS = (1, 2, 3, 4, 5)  # r5.2 ships 1-4; r6.2 adds scenario 5. Absent folders are skipped.

# Column whitelist per source table. `file.csv` never reads its `content` text column.
SOURCE_COLUMNS: dict[str, list[str]] = {
    "logon": ["id", "date", "user", "pc", "activity"],
    "device": ["id", "date", "user", "pc", "activity"],
    # First 8 columns only (`content` is dropped at parse time via usecols).
    "file": ["id", "date", "user", "pc", "filename", "activity", "to_removable_media", "from_removable_media"],
}

# Role -> unified tier. Anything not listed falls back to `Other`.
_SUP_ROLES = {
    "Supervisor", "Manager", "Director", "VicePresident", "President",
    "ChiefExecutiveOfficer", "LabManager", "ProjectManager",
}
_FIELD_OPS_ROLES = {"Technician", "FieldServiceEngineer"}
_ENGINEER_SUBSTRINGS = ("Engineer", "Scientist", "Programmer", "Developer", "Mathematician", "Physicist", "Statistician")

# Functional unit -> asset sensitivity (c1 highest). R&D core docs and decoys are c1, Manufacturing c2.
DOMAIN_SENSITIVITY: dict[str, int] = {
    "2 - ResearchAndEngineering": AssetSensitivity.C1_HIGH,
    "3 - Manufacturing": AssetSensitivity.C2_MEDIUM,
}
UNKNOWN_DOMAIN = "Unknown"
REMOVABLE_DRIVE = "r:\\"

ASSET_HOST_ACCESS = "host_access"
ASSET_REMOVABLE_MOUNT = "removable_mount"


def map_role_tier(role: str) -> str:
    """Map one of the 48 raw LDAP roles onto the unified 6-value `subject_role_tier`."""
    if role == "ITAdmin":
        return RoleTier.IT_ADMIN.value
    if role in _SUP_ROLES:
        return RoleTier.SUP.value
    if role == "ProductionLineWorker":
        return RoleTier.LINE_WORKER.value
    if role in _FIELD_OPS_ROLES:
        return RoleTier.FIELD_OPS.value
    if any(tok in role for tok in _ENGINEER_SUBSTRINGS):
        return RoleTier.ENGINEER.value
    return RoleTier.OTHER.value


def load_cert_answers(answers_dir: str | Path, *, dataset_tag: str = CERT_DATASET_TAG) -> tuple[pd.DataFrame, set[str]]:
    """Load `insiders.csv` (one `dataset` tag; 99 users for 5.2) and the exact malicious `event_id` set.

    Every scenario folder `r<dataset_tag>-<n>` that exists under `answers_dir` is scanned, so r5.2
    (scenarios 1-4) and r6.2 (1-5) both load without further code changes.
    """
    answers_dir = Path(answers_dir)
    insiders = pd.read_csv(answers_dir / "insiders.csv", dtype={"dataset": str})
    insiders = insiders.loc[insiders["dataset"] == dataset_tag].copy()
    insiders["start"] = pd.to_datetime(insiders["start"], format=CERT_DATE_FORMAT)
    insiders["end"] = pd.to_datetime(insiders["end"], format=CERT_DATE_FORMAT)
    insiders["scenario"] = insiders["scenario"].astype(int)
    insiders = insiders[["user", "scenario", "start", "end", "details"]].reset_index(drop=True)

    malicious_ids: set[str] = set()
    for scenario in CERT_SCENARIOS:
        # Per-scenario detail CSVs are headerless; column 1 is the exact `{XXXX-...}` event id.
        for path in sorted((answers_dir / f"r{dataset_tag}-{scenario}").glob("*.csv")):
            events = pd.read_csv(path, header=None, usecols=[0, 1], dtype=str)
            malicious_ids.update(events[1].str.strip("{} "))
    return insiders, malicious_ids


def load_point_in_time_ldap(ldap_dir: str | Path) -> pd.DataFrame:
    """Load 18 monthly LDAP snapshots and resolve `supervisor` name -> `supervisor_id` per month."""
    frames: list[pd.DataFrame] = []
    for path in sorted(Path(ldap_dir).glob("*.csv")):
        year, month = (int(part) for part in path.stem.split("-"))
        snap = pd.read_csv(path, dtype=str).fillna("")
        # `supervisor` stores employee_name; resolve it against the same month's roster only.
        name_to_id = snap.drop_duplicates("employee_name").set_index("employee_name")["user_id"]
        snap["supervisor_id"] = snap["supervisor"].map(name_to_id).fillna("")
        snap["month_idx"] = year * 12 + month
        # Raw strings are kept verbatim, including the `1 - Adminstration` misspelling.
        snap["functional_unit"] = snap["functional_unit"].replace("", UNKNOWN_DOMAIN)
        frames.append(
            snap[["month_idx", "user_id", "role", "functional_unit", "department", "supervisor_id"]]
        )
    return pd.concat(frames, ignore_index=True)


LDAP_ATTRS = ["role", "functional_unit", "department", "supervisor_id"]


def build_ldap_lookup(ldap_df: pd.DataFrame) -> pd.DataFrame:
    """Complete the `(user, month)` grid: attributes roll forward, leading gaps backfill.

    `ldap_active` stays False for months where the user is absent from that month's roster, so a
    later departure (or a later hire) is never attributed to an earlier month.
    """
    months = np.sort(ldap_df["month_idx"].unique())
    users = np.sort(ldap_df["user_id"].unique())
    grid = pd.MultiIndex.from_product([users, months], names=["user_id", "month_idx"]).to_frame(index=False)
    grid = grid.merge(ldap_df, on=["user_id", "month_idx"], how="left")
    grid["ldap_active"] = grid["role"].notna()
    user_groups = grid.groupby("user_id", sort=False)
    grid[LDAP_ATTRS] = (
        user_groups[LDAP_ATTRS].ffill().groupby(grid["user_id"], sort=False).bfill().fillna("").astype(str)
    )
    return grid


def attach_point_in_time_ldap(events: pd.DataFrame, ldap_lookup: pd.DataFrame) -> pd.DataFrame:
    """Join role / domain / supervisor by the event's own calendar month (strict point-in-time)."""
    month_idx = (events["timestamp"].dt.year * 12 + events["timestamp"].dt.month).rename("month_idx")
    joined = pd.concat([events.reset_index(drop=True), month_idx.reset_index(drop=True)], axis=1)
    joined = joined.merge(
        ldap_lookup, left_on=["subject_id", "month_idx"], right_on=["user_id", "month_idx"], how="left"
    )
    joined["subject_ldap_active"] = joined["ldap_active"].fillna(False).astype(bool)
    joined["subject_role_tier"] = joined["role"].fillna("").map(map_role_tier)
    joined["subject_domain"] = joined["functional_unit"].fillna(UNKNOWN_DOMAIN)
    joined["subject_supervisor_id"] = joined["supervisor_id"].fillna("")
    return joined.drop(columns=["month_idx", "user_id", *LDAP_ATTRS, "ldap_active"])


def _sampling_stratum(role: str, functional_unit: str, department: str) -> str:
    if role == "ITAdmin":
        return "ITAdmin"
    if role == "ProductionLineWorker":
        return "Manufacturing_ProductionLineWorker"
    if department == "3 - FieldService":
        return "FieldService_Technician"
    return functional_unit


def select_stratified_mvp_users(
    ldap_df: pd.DataFrame,
    insiders_df: pd.DataFrame,
    *,
    total_users: int = 300,
    seed: int = 42,
    preserve_supervisors: bool = True,
) -> set[str]:
    """Select all 99 malicious insiders plus stratified benign users across industrial domains.

    Benign supervisors of selected users are pulled in first so the `sup_pc` topology stays
    complete; the remaining slots are apportioned across strata in proportion to the benign
    population (largest remainder), then drawn with a fixed seed.
    """
    rng = np.random.RandomState(seed)
    latest = (
        ldap_df.sort_values("month_idx")
        .drop_duplicates("user_id", keep="last")
        .set_index("user_id")[["role", "functional_unit", "department", "supervisor_id"]]
    )
    insiders = set(insiders_df["user"])
    benign_pool = sorted(set(latest.index) - insiders)
    strata = {
        u: _sampling_stratum(*(latest.at[u, c] for c in ("role", "functional_unit", "department")))
        for u in latest.index
    }

    selected: set[str] = set(insiders)
    if preserve_supervisors:
        frontier = list(selected)
        while frontier and len(selected) < total_users:
            needed = {latest.at[u, "supervisor_id"] for u in frontier}
            needed = sorted(u for u in needed if u in latest.index and u not in selected and u not in insiders)
            rng.shuffle(needed)
            added = needed[: total_users - len(selected)]
            selected.update(added)
            frontier = added

    remaining = [u for u in benign_pool if u not in selected]
    slots = total_users - len(selected)
    population = pd.Series([strata[u] for u in benign_pool]).value_counts()
    raw = population * (slots / max(len(benign_pool), 1))
    quota = np.floor(raw).astype(int)
    remainder_order = (raw - quota).sort_values(ascending=False).index
    quota.loc[remainder_order[: int(round(raw.sum() - quota.sum()))]] += 1
    already = pd.Series([strata[u] for u in selected if u not in insiders]).value_counts()
    quota = (quota - already.reindex(quota.index).fillna(0).astype(int)).clip(lower=0)
    for stratum, count in quota.sort_values(ascending=False).items():
        candidates = [u for u in remaining if strata[u] == stratum]
        rng.shuffle(candidates)
        chosen = candidates[: int(count)]
        selected.update(chosen)
        chosen_set = set(chosen)
        remaining = [u for u in remaining if u not in chosen_set]
    if len(selected) < total_users:  # strata exhausted: fill from whatever is left
        rng.shuffle(remaining)
        selected.update(remaining[: total_users - len(selected)])
    return selected


def _attach_answers(events: pd.DataFrame, insiders: pd.DataFrame, malicious_ids: set[str]) -> pd.DataFrame:
    labels = insiders.rename(columns={"user": "subject_id"})[["subject_id", "scenario", "start", "end"]]
    out = events.merge(labels, on="subject_id", how="left")
    ts = out["timestamp"]
    in_window = out["scenario"].notna() & (ts >= out["start"]) & (ts <= out["end"])
    malicious = out["event_id"].isin(malicious_ids)
    out["eval_is_malicious_event"] = malicious.to_numpy()
    out["eval_is_insider_window"] = in_window.to_numpy()
    out["eval_scenario_id"] = np.where(malicious | in_window, out["scenario"], 0).astype("int8")
    out["eval_is_itadmin"] = (out["subject_role_tier"] == RoleTier.IT_ADMIN.value).to_numpy()
    return out.drop(columns=["scenario", "start", "end"])


def iter_cert_canonical_chunks(
    cert_dir: str | Path,
    *,
    selected_users: Iterable[str] | None = None,
    chunksize: int = 200_000,
    dataset_tag: str = CERT_DATASET_TAG,
) -> Iterator[pd.DataFrame]:
    """Yield canonical 12-field DataFrames from logon, device, and file (skipping `content`)."""
    cert_dir = Path(cert_dir)
    insiders, malicious_ids = load_cert_answers(cert_dir / "answers", dataset_tag=dataset_tag)
    ldap_lookup = build_ldap_lookup(load_point_in_time_ldap(cert_dir / "LDAP"))
    decoys = set(pd.read_csv(cert_dir / "decoy_file.csv")["decoy_filename"])
    selected = None if selected_users is None else set(selected_users)

    for source in ("logon", "device", "file"):
        reader = pd.read_csv(
            cert_dir / f"{source}.csv",
            usecols=SOURCE_COLUMNS[source],
            dtype={"id": str, "user": str, "pc": str},
            chunksize=chunksize,
        )
        for raw in reader:
            if selected is not None:
                raw = raw[raw["user"].isin(selected)]
            if raw.empty:
                continue
            out = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(raw["date"], format=CERT_DATE_FORMAT).dt.floor("s"),
                    "subject_id": raw["user"],
                    "host_id": raw["pc"],
                    "event_id": raw["id"].str.strip("{} "),
                    "source_type": source,
                }
            )
            activity = raw["activity"]
            if source == "logon":
                out["action_canonical"] = activity.map(
                    {"Logon": ActionCanonical.LOGON.value, "Logoff": ActionCanonical.LOGOFF.value}
                )
                out["asset_id"] = ASSET_HOST_ACCESS
                out["asset_sensitivity"] = AssetSensitivity.C3_LOW
                out["exfil_channel_flag"] = False
            elif source == "device":
                out["action_canonical"] = activity.map(
                    {"Connect": ActionCanonical.DEVICE_EVENT.value, "Disconnect": ActionCanonical.DEVICE_EVENT.value}
                )
                out["asset_id"] = ASSET_REMOVABLE_MOUNT
                out["asset_sensitivity"] = AssetSensitivity.C3_LOW
                out["exfil_channel_flag"] = False
                out["usb_mounted"] = activity.eq("Connect").to_numpy()
            else:
                out["action_canonical"] = activity.map(
                    {"File Open": ActionCanonical.FILE_READ.value, "File Write": ActionCanonical.FILE_WRITE.value}
                )
                out["exfil_channel_flag"] = raw["to_removable_media"].astype(bool).to_numpy()
                out["eval_is_decoy_hit"] = raw["filename"].isin(decoys).to_numpy()
            if "usb_mounted" not in out:
                out["usb_mounted"] = False
            if "eval_is_decoy_hit" not in out:
                out["eval_is_decoy_hit"] = False
            out = attach_point_in_time_ldap(out, ldap_lookup)

            if source == "file":
                filename = raw["filename"].astype(str)
                ext = filename.str.rsplit(".", n=1).str[-1].str.lower()
                ext = ext.where(filename.str.contains(r"\.", regex=True), "none")
                decoy = out["eval_is_decoy_hit"].to_numpy()
                removable = filename.str.lower().str.startswith(REMOVABLE_DRIVE).to_numpy()
                kind = np.where(decoy, "decoy", np.where(removable, "removable", "local"))
                # Shared logical assets: (kind | subject business domain | file suffix).
                out["asset_id"] = [f"{k}|{d}|{e}" for k, d, e in zip(kind, out["subject_domain"], ext)]
                sens = out["subject_domain"].map(DOMAIN_SENSITIVITY).astype("float64").fillna(AssetSensitivity.C3_LOW)
                out["asset_sensitivity"] = sens.astype("int8")
                out.loc[out["eval_is_decoy_hit"], "asset_sensitivity"] = AssetSensitivity.C1_HIGH

            # A-priori value only: the host/asset-domain version is injected by `splits.py`
            # from a train-only host-domain table (never fitted on the full ETL stream).
            out["cross_domain_flag"] = False
            out["is_own_host"] = pd.array([pd.NA] * len(out), dtype="boolean")
            yield _attach_answers(out, insiders, malicious_ids)
