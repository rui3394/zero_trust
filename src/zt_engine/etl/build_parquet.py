"""Unified Parquet exporter generating full, MVP-300, SPEDIA caches and ETL audit report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from zt_engine.data.splits import fit_dedicated_owner_pc
from zt_engine.etl.cert_adapter import (
    CERT_DATASET_TAG,
    UNKNOWN_DOMAIN,
    iter_cert_canonical_chunks,
    load_cert_answers,
    load_point_in_time_ldap,
    map_role_tier,
    select_stratified_mvp_users,
)
from zt_engine.etl.spedia_adapter import (
    UNLABELED_DOMAIN,
    _PARTITION_DOMAIN,
    transform_spedia_to_canonical,
)
from zt_engine.schema import ActionCanonical, RoleTier

CERT_KEY = "cert_r52"
SPEDIA_KEY = "spedia"

# Dictionary-encoded columns: integer codes indexing `vocab_and_maps.json`.
ENUM_COLUMNS: tuple[str, ...] = ("subject_role_tier", "subject_domain", "action_canonical")
DICT_COLUMNS: tuple[str, ...] = ("subject_id", "host_id", "asset_id", "source_type")
# `asset_id` is int32: r6.2 has more asset clusters than int16 can address (the others stay int16).
CODE_DTYPES: dict[str, str] = {
    "subject_role_tier": "int8",
    "subject_domain": "int16",
    "action_canonical": "int8",
    "subject_id": "int16",
    "host_id": "int16",
    "asset_id": "int32",
    "source_type": "int8",
    "subject_supervisor_id": "int16",
    "eval_insider_id": "int16",  # eval-only: the insider behind a malicious / insider-window event, -1 = none
    "asset_sensitivity": "int8",
}
SPEDIA_DOMAINS: tuple[str, ...] = (UNLABELED_DOMAIN, *sorted(_PARTITION_DOMAIN.values()))
USB_EXE_WRITE_ALERT = 0.9
ZSTD_LEVEL = 12


def mb(path: str | Path) -> float:
    return round(Path(path).stat().st_size / (1024 * 1024), 3)


def _enum_vocab() -> dict[str, list[str]]:
    return {
        "subject_role_tier": [tier.value for tier in RoleTier],
        "action_canonical": [action.value for action in ActionCanonical],
    }


def _subject_codes(values: pd.Series, users: list[str]) -> np.ndarray:
    """Codes of user names in the subject vocabulary; the empty name (no user) is `-1`."""
    names = values.astype(str)
    return np.where(names == "", -1, pd.Categorical(names, categories=users).codes)


def _encode(df: pd.DataFrame, dataset_key: str, vocab: dict[str, Any]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in ENUM_COLUMNS:
        out[col] = pd.Categorical(df[col].astype(str), categories=vocab["enums"][col]).codes
    for col in DICT_COLUMNS:
        out[col] = pd.Categorical(df[col].astype(str), categories=vocab["datasets"][dataset_key][col]).codes
    users = vocab["datasets"][dataset_key]["subject_id"]
    out["subject_supervisor_id"] = _subject_codes(df["subject_supervisor_id"], users)
    if "eval_insider_id" in df:
        out["eval_insider_id"] = _subject_codes(df["eval_insider_id"], users)
    out["asset_sensitivity"] = df["asset_sensitivity"].astype("int8")
    out["timestamp"] = df["timestamp"].astype("datetime64[s]")
    out["device_alert_level"] = df["device_alert_level"].astype("float32")
    for col in ("eval_wazuh_level", "eval_scenario_id"):
        if col in df:
            out[col] = df[col].astype("int8")
    for col in df.columns:
        if col not in out.columns and col not in ("event_id",):
            out[col] = df[col]
    for col, dtype in CODE_DTYPES.items():
        if col not in out:  # e.g. the SPEDIA frame has no insider attribution
            continue
        # -1 marks "absent"; anything above the dtype range would wrap silently.
        if len(out[col]) and int(out[col].max()) > np.iinfo(dtype).max:
            raise ValueError(f"{col}: more distinct values than {dtype} can address (got code {int(out[col].max())})")
        out[col] = out[col].astype(dtype)
    if "event_seq" in out:
        out["event_seq"] = out["event_seq"].astype("int32")
    eval_cols = [c for c in out.columns if c.startswith("eval_")]
    lead = ["timestamp", "subject_id", "subject_role_tier", "subject_domain", "host_id", "is_own_host",
            "asset_id", "asset_sensitivity", "action_canonical", "exfil_channel_flag", "device_alert_level",
            "cross_domain_flag"]
    rest = [c for c in out.columns if c not in lead and not c.startswith("eval_")]
    return out[lead + rest + sorted(eval_cols)]


def _decode(df: pd.DataFrame, dataset_key: str, vocab: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    for col in ENUM_COLUMNS:
        if col in out:
            out[col] = pd.Categorical.from_codes(out[col].to_numpy(), vocab["enums"][col])
    for col in DICT_COLUMNS:
        if col in out:
            out[col] = pd.Categorical.from_codes(out[col].to_numpy(), vocab["datasets"][dataset_key][col])
    users = np.asarray(vocab["datasets"][dataset_key]["subject_id"], dtype=object)
    for col in ("subject_supervisor_id", "eval_insider_id"):
        if col in out:
            codes = out[col].astype("int32").to_numpy()
            out[col] = pd.Categorical(np.where(codes >= 0, users[np.clip(codes, 0, None)], ""))
    return out


def load_vocab(vocab_json: str | Path) -> dict[str, Any]:
    with open(vocab_json, encoding="utf-8") as handle:
        return json.load(handle)


def load_canonical(parquet_path: str | Path, vocab_json: str | Path, *, dataset_key: str = CERT_KEY) -> pd.DataFrame:
    """Load a canonical Parquet with dictionary codes resolved back to categorical labels."""
    return _decode(pq.read_table(parquet_path).to_pandas(), dataset_key, load_vocab(vocab_json))


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    # Integer codes are stored plain (sorted runs compress extremely well); the monotonic event
    # sequence number is delta-encoded so it costs almost nothing.
    encodings = {name: "DELTA_BINARY_PACKED" for name in ("event_seq", "timestamp") if name in table.column_names}
    pq.write_table(
        table, path, compression="zstd", compression_level=ZSTD_LEVEL, use_dictionary=False,
        write_statistics=True, column_encoding=encodings,
    )


def _add_cert_device_alert(df: pd.DataFrame) -> None:
    """Causal USB mount state per (user, pc): Connect mounts, Disconnect unmounts."""
    mounted = df["usb_mounted"].astype("float32").where(df["source_type"].eq("device"))
    mounted = mounted.groupby([df["subject_id"], df["host_id"]], sort=False).ffill().fillna(0.0)
    exe_write = (
        df["action_canonical"].eq("File_Write")
        & df["exfil_channel_flag"]
        & df["asset_id"].astype(str).str.endswith("|exe")
    ).to_numpy()
    df["usb_mounted"] = mounted.gt(0.5).to_numpy()
    df["removable_exe_write"] = exe_write & mounted.gt(0.5).to_numpy()
    # A routine mount is NOT an alert: the alert channel only carries the executable write.
    # Whether a mount is unusual is decided by M2 against its per-user baseline.
    df["device_alert_level"] = np.where(df["removable_exe_write"], USB_EXE_WRITE_ALERT, 0.0).astype("float32")


def _null_rates(df: pd.DataFrame) -> dict[str, float]:
    rates = {col: float(df[col].isna().mean()) for col in df.columns}
    if "subject_supervisor_id" in df:
        rates["subject_supervisor_id"] = float(df["subject_supervisor_id"].isna().mean())
    return {k: round(v, 6) for k, v in rates.items()}


def _cert_summary(df: pd.DataFrame) -> dict[str, Any]:
    scenario = df["eval_scenario_id"]
    keyed = df["eval_is_malicious_event"]
    hits = df[keyed].groupby(scenario[keyed]).size()
    window = df[df["eval_is_insider_window"]].groupby(scenario[df["eval_is_insider_window"]]).size()
    owner = df["eval_insider_id"].astype(str)
    borrowed = keyed & (owner != df["subject_id"].astype(str))
    source = df["source_type"].astype(str)
    return {
        "rows": int(len(df)),
        "unique_users": int(df["subject_id"].nunique()),
        "unique_insiders": int(owner[owner != ""].nunique()),
        "insiders_by_scenario": {
            int(s): sorted(set(owner[keyed & (scenario == s)])) for s in sorted(set(scenario[keyed]))
        },
        "time_range": [str(df["timestamp"].min()), str(df["timestamp"].max())],
        "rows_by_source": {k: int(v) for k, v in df["source_type"].value_counts().items()},
        "malicious_event_hits_by_scenario": {int(k): int(v) for k, v in hits.items()},
        # Per source table: the `http` / `email` rows of an answer file never enter the control plane.
        "malicious_event_hits_by_scenario_and_source": {
            int(s): {src: int(v) for src, v in source[keyed & (scenario == s)].value_counts().items()}
            for s in sorted(set(scenario[keyed]))
        },
        "malicious_event_hits_total": int(keyed.sum()),
        "insider_window_hits_by_scenario": {int(k): int(v) for k, v in window.items()},
        "insider_window_hits_total": int(df["eval_is_insider_window"].sum()),
        # Impersonation (r6.2 S3): answer-keyed events recorded under a borrowed, non-insider account.
        "borrowed_account_events": {"count": int(borrowed.sum()), "accounts": sorted(set(df.loc[borrowed, "subject_id"].astype(str)))},
        "decoy_hits": {
            "benign": int((df["eval_is_decoy_hit"] & ~df["eval_is_insider_window"]).sum()),
            "insider_window": int((df["eval_is_decoy_hit"] & df["eval_is_insider_window"]).sum()),
        },
        "ldap_absent_share": float((~df["subject_ldap_active"]).mean()),
        "ldap_absent_by_insider_window": {
            "benign": int((~df["subject_ldap_active"] & ~df["eval_is_insider_window"]).sum()),
            "insider_window": int((~df["subject_ldap_active"] & df["eval_is_insider_window"]).sum()),
        },
        "supervisor_resolved_share": float((df["subject_supervisor_id"].astype(str) != "").mean()),
        "asset_clusters": int(df["asset_id"].nunique()),
    }


def build_all_parquets(config: dict[str, Any], *, base_dir: str | Path = ".") -> dict[str, Any]:
    """Execute CERT (r5.2 or r6.2) & SPEDIA ETL, export ZSTD Parquets + vocab maps, return audit summary."""
    base = Path(base_dir)
    raw_cfg, proc_cfg = config["raw_data"], config["processed_data"]
    sampling = config.get("mvp_sampling", {})
    seed = int(config.get("project", {}).get("seed", 42))
    dataset_tag = str(raw_cfg.get("cert_dataset_tag", CERT_DATASET_TAG))  # "5.2" (default) or "6.2"

    # ---- CERT ------------------------------------------------------------------------------
    string_cols = ("subject_id", "host_id", "asset_id", "subject_domain", "subject_role_tier", "source_type")
    # Each chunk is categorised as it arrives: it then holds one string object per distinct value
    # instead of one per cell (the 4,000-user stream has ~7M cells per column), which is what keeps
    # the accumulated stream small enough for a 16 GB ETL machine.
    use_canary_metadata = bool(
        config.get("context", {}).get("use_canary_metadata", raw_cfg.get("use_canary_metadata", True))
    )
    chunks = []
    for chunk in iter_cert_canonical_chunks(
        base / raw_cfg["cert_r52_dir"], dataset_tag=dataset_tag, use_canary_metadata=use_canary_metadata
    ):
        for col in string_cols:
            chunk[col] = chunk[col].astype("category")
        chunks.append(chunk)
    # Categories differ from chunk to chunk, so the concatenation is an object column that shares
    # those few string objects; the re-categorisation below then allocates no new strings.
    cert = pd.concat(chunks, ignore_index=True)
    del chunks
    for col in string_cols:
        cert[col] = cert[col].astype("category")
    cert = cert.sort_values(["subject_id", "timestamp"], kind="stable").reset_index(drop=True)
    # Global event sequence number: lets the MVP subset address rows of the full stream.
    cert["event_seq"] = np.arange(len(cert), dtype=np.int32)
    _add_cert_device_alert(cert)

    # Eval-only truth for `sup_pc`: an all-data owner table is allowed *as a label*, never as a feature.
    owner_truth = fit_dedicated_owner_pc(cert)
    host_owner = cert["host_id"].astype(str).map(owner_truth)
    cert["eval_is_sup_pc"] = (
        host_owner.notna()
        & (cert["subject_supervisor_id"].astype(str) != "")
        & (host_owner == cert["subject_supervisor_id"].astype(str))
    ).to_numpy()
    sup_pc_hits = cert[cert["eval_is_sup_pc"]].groupby(cert.loc[cert["eval_is_sup_pc"], "eval_scenario_id"]).size()

    # ---- SPEDIA -----------------------------------------------------------------------------
    spedia, host_map = transform_spedia_to_canonical(base / raw_cfg["spedia_csv"])
    vocab = _build_vocab(cert, spedia, base / raw_cfg["cert_r52_dir"] / "LDAP")

    ldap = load_point_in_time_ldap(base / raw_cfg["cert_r52_dir"] / "LDAP")
    insiders, _ = load_cert_answers(base / raw_cfg["cert_r52_dir"] / "answers", dataset_tag=dataset_tag)
    borrowed = sorted(
        set(
            cert.loc[
                cert["eval_is_malicious_event"]
                & (cert["eval_insider_id"].astype(str) != cert["subject_id"].astype(str)),
                "subject_id",
            ].astype(str)
        )
    )
    mvp_users = select_stratified_mvp_users(
        ldap,
        insiders,
        total_users=int(sampling.get("total_users", 300)),
        seed=seed,
        preserve_supervisors=bool(sampling.get("preserve_supervisors", True)),
        must_include=borrowed,
    )
    mvp = cert[cert["subject_id"].astype(str).isin(mvp_users)].copy()
    cert_out, mvp_out = _encode(cert, CERT_KEY, vocab), _encode(mvp, CERT_KEY, vocab)
    spedia_out = _encode(spedia, SPEDIA_KEY, vocab)

    vocab_path = base / proc_cfg["vocab_maps_json"]
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")

    tag_key = "r" + dataset_tag.replace(".", "")  # audit labels: `cert_r52_*` (r5.2), `cert_r62_*` (r6.2)
    full_key, mvp_key = f"cert_{tag_key}_canonical", f"cert_{tag_key}_mvp300"
    outputs = {
        full_key: (cert_out, proc_cfg["cert_full_parquet"], CERT_KEY),
        mvp_key: (mvp_out, proc_cfg["cert_parquet"], CERT_KEY),
        "spedia_canonical": (spedia_out, proc_cfg["spedia_parquet"], SPEDIA_KEY),
    }
    audit: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    for name, (frame, rel, key) in outputs.items():
        path = base / rel
        write_parquet(frame, path)
        audit["datasets"][name] = {"file": rel, "size_mb": mb(path), "rows": int(len(frame))}
    audit["total_size_mb"] = round(sum(d["size_mb"] for d in audit["datasets"].values()), 3)
    audit["cert_dataset_tag"] = dataset_tag
    audit["insider_window_rows_repaired"] = int(insiders.attrs.get("repaired_window_rows", 0))
    audit["datasets"][full_key].update(_cert_summary(cert))
    audit["datasets"][mvp_key].update(_cert_summary(mvp))
    audit["datasets"][full_key]["sup_pc_truth_hits_by_scenario"] = {int(k): int(v) for k, v in sup_pc_hits.items()}
    own_rows = mvp["eval_insider_id"].astype(str) == mvp["subject_id"].astype(str)  # the insiders' own events
    audit["datasets"][mvp_key]["selected_users"] = {
        "total": int(mvp["subject_id"].nunique()),
        "insiders": int(mvp.loc[mvp["eval_insider_id"].astype(str) != "", "eval_insider_id"].nunique()),
        "insiders_by_role_tier": {
            str(k): int(v)
            for k, v in mvp[own_rows & (mvp["eval_scenario_id"] > 0)]
            .groupby("subject_role_tier", observed=True)["subject_id"].nunique().items()
        },
        "benign_by_role_tier": {
            str(k): int(v)
            for k, v in ldap.assign(
                is_insider=ldap["user_id"].isin(set(insiders["user"])), in_mvp=ldap["user_id"].isin(mvp_users)
            ).query("~is_insider and in_mvp")
            .drop_duplicates("user_id")
            .assign(subject_role_tier=lambda d: d["role"].map(map_role_tier))
            .groupby("subject_role_tier").size().items()
        },
    }
    test_end = pd.Timestamp(config["split"]["test"][1]) + pd.Timedelta(days=1)
    audit["datasets"][full_key]["rows_beyond_test_window"] = int((cert["timestamp"] >= test_end).sum())
    sp = spedia
    audit["datasets"]["spedia_canonical"].update(
        {
            "size_target_mb": 10,
            "unique_users": int(sp["subject_id"].nunique()),
            "unique_hosts": int(sp["host_id"].nunique()),
            "time_range": [str(sp["timestamp"].min()), str(sp["timestamp"].max())],
            "rows_by_action": {str(k): int(v) for k, v in sp["action_canonical"].value_counts().items()},
            "eval_counts": {c: int(sp[c].sum()) for c in sp.columns if c.startswith("eval_is_") or c.startswith("eval_high") or c.startswith("eval_all")},
            "null_user_rows_filled": int(sp["subject_id"].astype(str).str.startswith("unknown_").sum()),
            "asset_clusters": int(sp["asset_id"].nunique()),
            "domains": {str(k): int(v) for k, v in sp["subject_domain"].value_counts().items()},
        }
    )
    for key, frame in ((full_key, cert), (mvp_key, mvp), ("spedia_canonical", spedia)):
        audit["datasets"][key]["null_rates"] = _null_rates(frame)
    audit_path = base / proc_cfg["etl_audit_json"]
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    # Eval-only map for analysts; deliberately kept out of the vocabulary/feature namespace.
    (vocab_path.parent / "spedia_host_anon_map_EVAL_ONLY.json").write_text(
        json.dumps({"warning": "EVALUATION ONLY. Contains atacante/_simulation prefixes. Never a model feature.",
                    "agent_name_to_host_id": host_map}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return audit


def _build_vocab(cert: pd.DataFrame, spedia: pd.DataFrame, ldap_dir: str | Path) -> dict[str, Any]:
    cert_domains = sorted(set(load_point_in_time_ldap(ldap_dir)["functional_unit"]) | {UNKNOWN_DOMAIN})
    domains = cert_domains + [d for d in SPEDIA_DOMAINS if d not in cert_domains]
    enums = _enum_vocab()
    enums["subject_domain"] = domains
    return {
        "version": 1,
        "note": "Integer codes index these lists; -1 = unknown. Eval-only maps live in a separate file.",
        "enums": enums,
        "datasets": {
            CERT_KEY: {c: sorted(cert[c].astype(str).unique()) for c in DICT_COLUMNS},
            SPEDIA_KEY: {c: sorted(spedia[c].astype(str).unique()) for c in DICT_COLUMNS},
        },
    }
