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

# Functional unit -> asset sensitivity (c1 highest): one rule for both releases. R&D documents and
# decoys are c1, Manufacturing c2, every other unit c3. r5.2 names its units coarsely
# (`2 - ResearchAndEngineering`, `3 - Manufacturing`); r6.2 splits them by market
# (`3 - ResearchAndEngineering_Government_Domestic`, `5 - Manufacturing_Commercial`, ...), so the
# r5.2 table alone would leave every r6.2 asset at c3 and switch the cross-department rules off.
DOMAIN_SENSITIVITY: dict[str, int] = {
    "2 - ResearchAndEngineering": AssetSensitivity.C1_HIGH,
    "3 - Manufacturing": AssetSensitivity.C2_MEDIUM,
    "2 - ResearchAndEngineering_Commercial": AssetSensitivity.C1_HIGH,
    "3 - ResearchAndEngineering_Government_Domestic": AssetSensitivity.C1_HIGH,
    "4 - ResearchAndEngineering_Government_Foreign": AssetSensitivity.C1_HIGH,
    "5 - Manufacturing_Commercial": AssetSensitivity.C2_MEDIUM,
    "6 - Manufacturing_Government": AssetSensitivity.C2_MEDIUM,
}
UNKNOWN_DOMAIN = "Unknown"
REMOVABLE_DRIVE = "r:\\"

ASSET_HOST_ACCESS = "host_access"
ASSET_REMOVABLE_MOUNT = "removable_mount"

# Raw `activity` -> canonical action per source table. r6.2 adds `File Copy` and `File Delete`: both
# change the file system (a copy writes its destination, so an executable copied to a removable drive
# is still an executable write), which keeps the sealed 8-class taxonomy. An activity that is not
# listed here is an error, never a silently "unknown" action.
FILE_ACTIONS: dict[str, str] = {
    "File Open": ActionCanonical.FILE_READ.value,
    "File Write": ActionCanonical.FILE_WRITE.value,
    "File Copy": ActionCanonical.FILE_WRITE.value,
    "File Delete": ActionCanonical.FILE_WRITE.value,
}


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


def _answer_path(answers_dir: Path, dataset_tag: str, scenario: int, details: str) -> Path:
    """The answer file an insider row names in `details`, in either public layout.

    r6.2 ships one flat file per scenario (`r6.2-1.csv`); r5.2 ships a folder per scenario with one
    file per insider (`r5.2-2/r5.2-2-BYO1846.csv`). Rows are `source,{id},date,user,...` in both.
    """
    flat = answers_dir / details
    if flat.is_file():
        return flat
    nested = answers_dir / f"r{dataset_tag}-{scenario}" / details
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"answer file {details!r} of dataset {dataset_tag} is neither at {flat} nor at {nested}")


def load_cert_answers(
    answers_dir: str | Path, *, dataset_tag: str = CERT_DATASET_TAG
) -> tuple[pd.DataFrame, dict[str, tuple[str, ...]]]:
    """Load `insiders.csv` (one `dataset` tag; 99 users for 5.2, 5 for 6.2) and the answer-keyed events.

    Returns the insider table and, per answer-keyed event id, the insiders whose answer file lists it
    (a tuple of one; two r5.2 events appear under two insiders). The file of an insider is the one
    its own row names in `details`: r5.2 scenarios 1-4 are shared by dozens of insiders, so a
    scenario number identifies no one, and `_attach_answers` credits every keyed event to the
    insider who performed it, never to a borrowed account (r6.2 S3 impersonates `HIS1706`).

    Defects of the published files are repaired or refused explicitly rather than mislabelling:
    * `insiders.csv` holds a malformed start for r6.2 `CDE1846` (`/21/2011 11:43:39`). An unparsable
      window bound falls back to that insider's first / last answer-keyed event time.
    * A tag whose answer files are missing yields no keyed event, which would silently evaluate with
      zero positives; that is an error.
    """
    answers_dir = Path(answers_dir)
    insiders = pd.read_csv(answers_dir / "insiders.csv", dtype={"dataset": str})
    insiders = insiders.loc[insiders["dataset"] == dataset_tag].copy()
    if insiders.empty:
        raise ValueError(f"{answers_dir / 'insiders.csv'} has no rows for dataset '{dataset_tag}'")
    if insiders["user"].duplicated().any():  # one window and one answer file per insider
        dup = sorted(set(insiders.loc[insiders["user"].duplicated(), "user"]))
        raise ValueError(f"dataset '{dataset_tag}' lists {dup} more than once in insiders.csv")
    insiders["start"] = pd.to_datetime(insiders["start"], format=CERT_DATE_FORMAT, errors="coerce")
    insiders["end"] = pd.to_datetime(insiders["end"], format=CERT_DATE_FORMAT, errors="coerce")
    insiders["scenario"] = insiders["scenario"].astype(int)
    insiders = insiders[["user", "scenario", "start", "end", "details"]].reset_index(drop=True)

    listed: dict[str, list[str]] = {}
    first_event, last_event = {}, {}
    for row in insiders.itertuples():
        # Per-scenario detail CSVs are headerless; column 1 is the exact `{XXXX-...}` event id,
        # column 2 its time. Only the three leading columns are read (rows have variable width).
        events = pd.read_csv(
            _answer_path(answers_dir, dataset_tag, row.scenario, row.details), header=None, usecols=[0, 1, 2], dtype=str
        )
        events = events.loc[events[1].notna()]
        for event_id in events[1].str.strip("{} ").unique():
            listed.setdefault(event_id, []).append(row.user)
        when = pd.to_datetime(events[2], format=CERT_DATE_FORMAT, errors="coerce").dropna()
        if len(when):
            first_event[row.user] = min(first_event.get(row.user, when.min()), when.min())
            last_event[row.user] = max(last_event.get(row.user, when.max()), when.max())
    if not listed:
        raise ValueError(f"no answer-keyed events for dataset '{dataset_tag}': every file named in {answers_dir / 'insiders.csv'} is empty")
    repaired = insiders["start"].isna() | insiders["end"].isna()
    for column, fallback in (("start", first_event), ("end", last_event)):
        missing = insiders[column].isna()
        insiders.loc[missing, column] = insiders.loc[missing, "user"].map(fallback)
    if insiders[["start", "end"]].isna().to_numpy().any():
        bad = insiders.loc[insiders["start"].isna() | insiders["end"].isna(), "user"].tolist()
        raise ValueError(f"insider window bounds cannot be resolved for {bad}")
    insiders.attrs["repaired_window_rows"] = int(repaired.sum())
    return insiders, {event_id: tuple(sorted(set(users))) for event_id, users in listed.items()}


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
    """Complete the `(user, month)` grid using strictly causal forward-fill only.

    `ldap_active` stays False for months where the user is absent from that month's roster.
    Pre-hire months before a user's first roster appearance never backfill from future snapshots:
    `functional_unit` defaults to `"Unknown"` and `role`/`department`/`supervisor_id` stay empty.
    """
    months = np.sort(ldap_df["month_idx"].unique())
    users = np.sort(ldap_df["user_id"].unique())
    grid = pd.MultiIndex.from_product([users, months], names=["user_id", "month_idx"]).to_frame(index=False)
    grid = grid.merge(ldap_df, on=["user_id", "month_idx"], how="left")
    grid["ldap_active"] = grid["role"].notna()
    user_groups = grid.groupby("user_id", sort=False)
    filled = user_groups[LDAP_ATTRS].ffill()
    filled["functional_unit"] = filled["functional_unit"].fillna(UNKNOWN_DOMAIN).replace("", UNKNOWN_DOMAIN)
    for col in ("role", "department", "supervisor_id"):
        filled[col] = filled[col].fillna("")
    grid[LDAP_ATTRS] = filled.astype(str)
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
    joined["subject_domain"] = joined["functional_unit"].replace("", UNKNOWN_DOMAIN).fillna(UNKNOWN_DOMAIN)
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
    must_include: Iterable[str] = (),
) -> set[str]:
    """Select all malicious insiders plus stratified benign users across industrial domains.

    `must_include` adds accounts that must be in the subset although they are not insiders (the
    borrowed accounts holding answer-keyed events of an impersonation scenario); like insiders they
    are always taken and never drawn from the benign pool.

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
    insiders = set(insiders_df["user"]) | set(must_include)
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


def _attach_answers(
    events: pd.DataFrame, insiders: pd.DataFrame, answer_owners: dict[str, tuple[str, ...]]
) -> pd.DataFrame:
    labels = insiders.rename(columns={"user": "subject_id"})[["subject_id", "scenario", "start", "end"]]
    out = events.merge(labels, on="subject_id", how="left")
    ts = out["timestamp"]
    in_window = out["scenario"].notna() & (ts >= out["start"]) & (ts <= out["end"])
    listed = out["event_id"].map(answer_owners)  # the insiders whose answer file lists the event; NaN: none
    malicious = listed.notna().to_numpy()
    rows = np.flatnonzero(malicious)
    subject = out["subject_id"].astype(str).to_numpy()
    # Who performed a keyed event: its own account whenever that account is among the insiders
    # listing it (two r5.2 events are listed under two), otherwise the insider whose file lists it:
    # an impersonation scenario records events under a borrowed account that is no insider.
    identity = pd.Series(np.nan, index=out.index, dtype=object)
    identity.iloc[rows] = [subject[i] if subject[i] in listed.iat[i] else listed.iat[i][0] for i in rows]
    scenario_of = dict(zip(insiders["user"], insiders["scenario"]))
    # A keyed event carries its performer's scenario: an impersonated row has no scenario of its own.
    scenario_id = np.where(
        malicious, identity.map(scenario_of).fillna(0).to_numpy(), np.where(in_window, out["scenario"].fillna(0).to_numpy(), 0.0)
    )
    out["eval_is_malicious_event"] = malicious
    out["eval_is_insider_window"] = in_window.to_numpy()
    out["eval_scenario_id"] = scenario_id.astype("int8")
    out["eval_is_itadmin"] = (out["subject_role_tier"] == RoleTier.IT_ADMIN.value).to_numpy()
    # Eval-only attribution: the insider behind a malicious event or an insider-window event (the
    # borrowed account of an impersonation scenario is never itself an insider), "" otherwise.
    out["eval_insider_id"] = np.where(
        malicious, identity.fillna(""), np.where(in_window, out["subject_id"].astype(str), "")
    )
    return out.drop(columns=["scenario", "start", "end"])


def strip_canary_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Scrub decoy/canary metadata from `asset_id` and `asset_sensitivity`, preserving `eval_is_decoy_hit`.

    Allows pre-built canonical Parquets to run cleanly under `use_canary_metadata=False` with zero
    decoy leakage into features: `decoy|<domain>|<ext>` is mapped back to `removable|...` (when
    `exfil_channel_flag` is True) or `local|...`, and `asset_sensitivity` on file/decoy rows is
    recomputed strictly from business-domain rules (`DOMAIN_SENSITIVITY`).
    """
    out = df.copy()
    asset_str = out["asset_id"].astype(str)
    decoy_prefix = asset_str.str.startswith("decoy|").to_numpy()
    exfil = (
        out["exfil_channel_flag"].fillna(False).to_numpy(dtype=bool)
        if "exfil_channel_flag" in out.columns
        else np.zeros(len(out), dtype=bool)
    )
    if decoy_prefix.any():
        prefixes = np.where(exfil[decoy_prefix], "removable|", "local|")
        old_vals = asset_str.to_numpy(dtype=object)
        updated = old_vals.copy()
        updated[decoy_prefix] = [p + s[6:] for p, s in zip(prefixes, old_vals[decoy_prefix])]
        if isinstance(out["asset_id"].dtype, pd.CategoricalDtype):
            out["asset_id"] = pd.Categorical(updated)
        else:
            out["asset_id"] = updated
    elif isinstance(out["asset_id"].dtype, pd.CategoricalDtype):
        if any(str(c).startswith("decoy|") for c in out["asset_id"].cat.categories):
            out["asset_id"] = out["asset_id"].cat.remove_unused_categories()

    is_file = (
        out["source_type"].astype(str).eq("file").to_numpy()
        if "source_type" in out.columns
        else np.zeros(len(out), dtype=bool)
    )
    is_decoy = (
        out["eval_is_decoy_hit"].fillna(False).to_numpy(dtype=bool)
        if "eval_is_decoy_hit" in out.columns
        else np.zeros(len(out), dtype=bool)
    )
    recompute = is_file | is_decoy | decoy_prefix
    if recompute.any():
        sens = (
            out.loc[recompute, "subject_domain"]
            .astype(str)
            .map(DOMAIN_SENSITIVITY)
            .astype("float64")
            .fillna(AssetSensitivity.C3_LOW)
            .astype("int8")
            .to_numpy()
        )
        cur_sens = out["asset_sensitivity"].to_numpy(dtype="int8").copy()
        cur_sens[recompute] = sens
        out["asset_sensitivity"] = cur_sens
    return out


def iter_cert_canonical_chunks(
    cert_dir: str | Path,
    *,
    selected_users: Iterable[str] | None = None,
    chunksize: int = 200_000,
    dataset_tag: str = CERT_DATASET_TAG,
    use_canary_metadata: bool = True,
) -> Iterator[pd.DataFrame]:
    """Yield canonical 12-field DataFrames from logon, device, and file (skipping `content`)."""
    cert_dir = Path(cert_dir)
    insiders, malicious_ids = load_cert_answers(cert_dir / "answers", dataset_tag=dataset_tag)
    ldap_lookup = build_ldap_lookup(load_point_in_time_ldap(cert_dir / "LDAP"))
    decoy_path = cert_dir / "decoy_file.csv"
    decoys = set(pd.read_csv(decoy_path)["decoy_filename"]) if decoy_path.is_file() else set()
    selected = None if selected_users is None else set(selected_users)

    for source in ("logon", "device", "file"):
        csv_path = cert_dir / f"{source}.csv"
        header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
        r42_file_schema = source == "file" and "activity" not in header_cols
        usecols = ["id", "date", "user", "pc", "filename"] if r42_file_schema else SOURCE_COLUMNS[source]
        reader = pd.read_csv(
            csv_path,
            usecols=usecols,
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
            if source == "logon":
                activity = raw["activity"]
                out["action_canonical"] = activity.map(
                    {"Logon": ActionCanonical.LOGON.value, "Logoff": ActionCanonical.LOGOFF.value}
                )
                out["asset_id"] = ASSET_HOST_ACCESS
                out["asset_sensitivity"] = AssetSensitivity.C3_LOW
                out["exfil_channel_flag"] = False
            elif source == "device":
                activity = raw["activity"]
                out["action_canonical"] = activity.map(
                    {"Connect": ActionCanonical.DEVICE_EVENT.value, "Disconnect": ActionCanonical.DEVICE_EVENT.value}
                )
                out["asset_id"] = ASSET_REMOVABLE_MOUNT
                out["asset_sensitivity"] = AssetSensitivity.C3_LOW
                out["exfil_channel_flag"] = False
                out["usb_mounted"] = activity.eq("Connect").to_numpy()
            elif r42_file_schema:
                # CERT r4.2 `file.csv` has no `activity`/`to_removable_media` columns: per r4.2 readme,
                # every entry represents a file copy to a removable media device.
                activity = pd.Series("File Copy", index=raw.index)
                out["action_canonical"] = ActionCanonical.FILE_WRITE.value
                out["exfil_channel_flag"] = True
                out["eval_is_decoy_hit"] = False
            else:
                activity = raw["activity"]
                out["action_canonical"] = activity.map(FILE_ACTIONS)
                out["exfil_channel_flag"] = raw["to_removable_media"].astype(bool).to_numpy()
                out["eval_is_decoy_hit"] = raw["filename"].isin(decoys).to_numpy()
            if out["action_canonical"].isna().any():
                unknown = sorted(set(activity[out["action_canonical"].isna().to_numpy()]))
                raise ValueError(f"{source}.csv: activity values without a canonical action: {unknown}")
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
                if r42_file_schema:
                    removable = np.ones(len(out), dtype=bool)
                else:
                    removable = filename.str.lower().str.startswith(REMOVABLE_DRIVE).to_numpy()
                if use_canary_metadata:
                    kind = np.where(decoy, "decoy", np.where(removable, "removable", "local"))
                else:
                    kind = np.where(removable, "removable", "local")
                # Shared logical assets: (kind | subject business domain | file suffix).
                out["asset_id"] = [f"{k}|{d}|{e}" for k, d, e in zip(kind, out["subject_domain"], ext)]
                sens = out["subject_domain"].map(DOMAIN_SENSITIVITY).astype("float64").fillna(AssetSensitivity.C3_LOW)
                out["asset_sensitivity"] = sens.astype("int8")
                if use_canary_metadata:
                    out.loc[out["eval_is_decoy_hit"], "asset_sensitivity"] = AssetSensitivity.C1_HIGH

            # A-priori value only: the host/asset-domain version is injected by `splits.py`
            # from a train-only host-domain table (never fitted on the full ETL stream).
            out["cross_domain_flag"] = False
            out["is_own_host"] = pd.array([pd.NA] * len(out), dtype="boolean")
            yield _attach_answers(out, insiders, malicious_ids)
