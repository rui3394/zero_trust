"""LANL 2015 (Cyber1) fair, unfiltered streaming ETL -> daily ZSTD Parquet partitions.

Strictly follows the Larroche (LMDEval, arXiv:2607.29390) and AuthBench (2026) anti-inflation rules:
  1. Keeps ALL remote `LogOn` authentication events (`src_host != dst_host`, `orientation == "LogOn"`):
     - NO NTLM-only filtering (keeps Kerberos, NTLM, Negotiate, ?, and all other auth packages);
     - NO dropping machine accounts (`Cxxx$`), local accounts, or built-in principals (`SYSTEM`,
       `ANONYMOUS LOGON`, `LOCAL SERVICE`);
     - NO downsampling of benign users or administrators.
  2. Streams `auth.txt.gz` line-by-line with bounded memory (< 2 GB peak RSS) into 58 daily
     ZSTD-compressed Parquet files (`day_00.parquet .. day_57.parquet`) with compact integer IDs.
  3. Matches `redteam.txt.gz` (749 raw / 715 unique compromise records) by exact
     `(time, src_user@domain, src_host, dst_host)` tuple and audits zero red-team overlap before
     the first attack timestamp (`t = 150,885 s`, ~41.91 hours).
  4. Optionally aggregates `proc.txt.gz` into hourly `(day, hour, user_id, host_id)` process counts
     for the `auth + proc` control-plane enrichment ablation (never touching `flows.txt`, which
     covers only 23% of hosts and stops after Day 29).
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SECONDS_PER_DAY = 86_400
FIRST_REDTEAM_SEC = 150_885  # exact timestamp of first LANL 2015 redteam event (~41.91h)
DEFAULT_TRAIN_END_SEC = 126_000  # 35.0 hours (strictly before first redteam)
DEFAULT_VAL_END_SEC = FIRST_REDTEAM_SEC  # 41.91 hours (0 redteam in Train & Val)

SCHEMA = pa.schema(
    [
        ("time", pa.int32()),
        ("src_user_id", pa.int32()),
        ("dst_user_id", pa.int32()),
        ("src_dom_id", pa.int16()),
        ("dst_dom_id", pa.int16()),
        ("src_host_id", pa.int32()),
        ("dst_host_id", pa.int32()),
        ("auth_type_id", pa.int16()),
        ("logon_type_id", pa.int16()),
        ("is_success", pa.bool_()),
        ("is_redteam", pa.bool_()),
    ]
)


def load_redteam_tuples(redteam_gz: str | Path) -> tuple[set[tuple[int, str, str, str]], int, int]:
    """Load `redteam.txt.gz` (`time,user@domain,src_computer,dst_computer`)."""
    tuples: set[tuple[int, str, str, str]] = set()
    raw_rows = 0
    min_ts = 10**12
    path = Path(redteam_gz)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 4:
                continue
            raw_rows += 1
            ts = int(parts[0])
            min_ts = min(min_ts, ts)
            tuples.add((ts, parts[1], parts[2], parts[3]))
    return tuples, raw_rows, (min_ts if raw_rows else -1)


def _split_user_domain(token: str) -> tuple[str, str]:
    if "@" in token:
        u, d = token.split("@", 1)
        return u, d
    return token, "?"


def build_lanl_daily_parquets(
    lanl_dir: str | Path,
    out_dir: str | Path,
    *,
    max_days: int | None = None,
    flush_rows: int = 1_000_000,
) -> dict[str, Any]:
    """Stream `auth.txt.gz` + `redteam.txt.gz` into daily Parquet files under `out_dir/days/`."""
    t0 = time.perf_counter()
    lanl_path = Path(lanl_dir)
    out_path = Path(out_dir)
    days_dir = out_path / "days"
    days_dir.mkdir(parents=True, exist_ok=True)

    auth_file = lanl_path / "auth.txt.gz"
    if not auth_file.exists():
        auth_file = lanl_path / "auth.txt"
    redteam_file = lanl_path / "redteam.txt.gz"
    if not redteam_file.exists():
        redteam_file = lanl_path / "redteam.txt"

    redteam_set, redteam_raw_rows, first_rt_ts = load_redteam_tuples(redteam_file)
    redteam_by_time: dict[int, set[tuple[str, str, str]]] = {}
    for ts, u, sh, dh in redteam_set:
        redteam_by_time.setdefault(ts, set()).add((u, sh, dh))

    user_vocab: dict[str, int] = {}
    dom_vocab: dict[str, int] = {}
    host_vocab: dict[str, int] = {}
    auth_vocab: dict[str, int] = {}
    logon_vocab: dict[str, int] = {}

    def _intern(vocab: dict[str, int], key: str) -> int:
        idx = vocab.get(key)
        if idx is None:
            idx = len(vocab)
            vocab[key] = idx
        return idx

    # Per-day open ParquetWriters (kept bounded by flushing current day once day advances,
    # since `auth.txt.gz` is chronologically sorted!).
    writers: dict[int, pq.ParquetWriter] = {}
    day_row_counts: dict[int, int] = {}
    day_rt_counts: dict[int, int] = {}
    matched_unique_rt: set[tuple[int, str, str, str]] = set()

    # Column buffers for the current day
    cur_day = -1
    buf_time: list[int] = []
    buf_su: list[int] = []
    buf_du: list[int] = []
    buf_sd: list[int] = []
    buf_dd: list[int] = []
    buf_sh: list[int] = []
    buf_dh: list[int] = []
    buf_at: list[int] = []
    buf_lt: list[int] = []
    buf_ok: list[bool] = []
    buf_rt: list[bool] = []

    def _flush(day: int) -> None:
        if not buf_time:
            return
        w = writers.get(day)
        if w is None:
            w = pq.ParquetWriter(
                days_dir / f"day_{day:02d}.parquet",
                SCHEMA,
                compression="zstd",
                compression_level=6,
            )
            writers[day] = w
        table = pa.table(
            {
                "time": pa.array(buf_time, type=pa.int32()),
                "src_user_id": pa.array(buf_su, type=pa.int32()),
                "dst_user_id": pa.array(buf_du, type=pa.int32()),
                "src_dom_id": pa.array(buf_sd, type=pa.int16()),
                "dst_dom_id": pa.array(buf_dd, type=pa.int16()),
                "src_host_id": pa.array(buf_sh, type=pa.int32()),
                "dst_host_id": pa.array(buf_dh, type=pa.int32()),
                "auth_type_id": pa.array(buf_at, type=pa.int16()),
                "logon_type_id": pa.array(buf_lt, type=pa.int16()),
                "is_success": pa.array(buf_ok, type=pa.bool_()),
                "is_redteam": pa.array(buf_rt, type=pa.bool_()),
            },
            schema=SCHEMA,
        )
        w.write_table(table)
        day_row_counts[day] = day_row_counts.get(day, 0) + len(buf_time)
        day_rt_counts[day] = day_rt_counts.get(day, 0) + int(sum(buf_rt))
        buf_time.clear()
        buf_su.clear()
        buf_du.clear()
        buf_sd.clear()
        buf_dd.clear()
        buf_sh.clear()
        buf_dh.clear()
        buf_at.clear()
        buf_lt.clear()
        buf_ok.clear()
        buf_rt.clear()

    total_raw_lines = 0
    kept_remote_logon = 0
    matched_rt_events = 0
    rt_before_val_end = 0
    max_ts_seen = 0

    opener = gzip.open if auth_file.suffix == ".gz" else open
    try:
        with opener(auth_file, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                total_raw_lines += 1
                parts = line.rstrip("\r\n").split(",")
                if len(parts) < 9:
                    continue
                # Fast pre-filter: keep ALL remote LogOn events (zero NTLM/account filtering).
                if parts[7] != "LogOn":
                    continue
                sh, dh = parts[3], parts[4]
                if sh == dh:
                    continue
                ts = int(parts[0])
                day = ts // SECONDS_PER_DAY
                if max_days is not None and day >= max_days:
                    break
                if day != cur_day:
                    if cur_day >= 0:
                        _flush(cur_day)
                        # Close writer for strictly past days (auth.txt is monotonically sorted by second)
                        if cur_day in writers and day > cur_day:
                            writers.pop(cur_day).close()
                    cur_day = day

                su_full, du_full = parts[1], parts[2]
                _, sdom = _split_user_domain(su_full)
                _, ddom = _split_user_domain(du_full)
                is_rt = False
                rt_candidates = redteam_by_time.get(ts)
                if rt_candidates is not None and (su_full, sh, dh) in rt_candidates:
                    is_rt = True
                    matched_rt_events += 1
                    matched_unique_rt.add((ts, su_full, sh, dh))
                    if ts < DEFAULT_VAL_END_SEC:
                        rt_before_val_end += 1

                buf_time.append(ts)
                buf_su.append(_intern(user_vocab, su_full))
                buf_du.append(_intern(user_vocab, du_full))
                buf_sd.append(_intern(dom_vocab, sdom))
                buf_dd.append(_intern(dom_vocab, ddom))
                buf_sh.append(_intern(host_vocab, sh))
                buf_dh.append(_intern(host_vocab, dh))
                buf_at.append(_intern(auth_vocab, parts[5]))
                buf_lt.append(_intern(logon_vocab, parts[6]))
                buf_ok.append(parts[8] == "Success")
                buf_rt.append(is_rt)
                kept_remote_logon += 1
                if ts > max_ts_seen:
                    max_ts_seen = ts

                if len(buf_time) >= flush_rows:
                    _flush(cur_day)
                if total_raw_lines % 50_000_000 == 0:
                    print(
                        f"[lanl-etl] scanned {total_raw_lines/1e6:.0f}M raw | kept {kept_remote_logon/1e6:.1f}M remote LogOn | "
                        f"day={cur_day} | matched_rt={matched_rt_events} | elapsed={time.perf_counter()-t0:.0f}s",
                        flush=True,
                    )
        if cur_day >= 0:
            _flush(cur_day)
    finally:
        for w in writers.values():
            w.close()

    # Invert vocabs into index-ordered lists for compact storage.
    def _to_list(v: dict[str, int]) -> list[str]:
        arr = [""] * len(v)
        for k, i in v.items():
            arr[i] = k
        return arr

    vocab = {
        "users": _to_list(user_vocab),
        "domains": _to_list(dom_vocab),
        "hosts": _to_list(host_vocab),
        "auth_types": _to_list(auth_vocab),
        "logon_types": _to_list(logon_vocab),
    }
    (out_path / "lanl_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    audit = {
        "total_raw_lines": int(total_raw_lines),
        "kept_remote_logon_rows": int(kept_remote_logon),
        "days_written": len(day_row_counts),
        "max_timestamp_sec": int(max_ts_seen),
        "unique_users": len(user_vocab),
        "unique_hosts": len(host_vocab),
        "unique_domains": len(dom_vocab),
        "auth_types": vocab["auth_types"],
        "logon_types": vocab["logon_types"],
        "redteam_raw_rows": int(redteam_raw_rows),
        "redteam_unique_tuples": len(redteam_set),
        "redteam_first_ts_sec": int(first_rt_ts),
        "redteam_matched_events": int(matched_rt_events),
        "redteam_matched_unique": len(matched_unique_rt),
        "redteam_before_val_end": int(rt_before_val_end),
        "day_row_counts": {str(k): int(v) for k, v in sorted(day_row_counts.items())},
        "day_rt_counts": {str(k): int(v) for k, v in sorted(day_rt_counts.items()) if v > 0},
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_path / "lanl_etl_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[lanl-etl] DONE in {audit['elapsed_seconds']}s | kept={kept_remote_logon:,} rows across {audit['days_written']} days | "
        f"users={audit['unique_users']:,} hosts={audit['unique_hosts']:,} | matched_rt={matched_rt_events} (unique {len(matched_unique_rt)}/{len(redteam_set)})",
        flush=True,
    )
    return audit


def build_lanl_proc_hourly(
    lanl_dir: str | Path,
    out_dir: str | Path,
    *,
    max_days: int | None = None,
) -> dict[str, Any]:
    """Stream `proc.txt.gz` into hourly `(hour_bin, user_id, host_id) -> proc_starts` Parquet for auth+proc ablation."""
    t0 = time.perf_counter()
    lanl_path = Path(lanl_dir)
    out_path = Path(out_dir)
    vocab = json.loads((out_path / "lanl_vocab.json").read_text(encoding="utf-8"))
    u_map = {u: i for i, u in enumerate(vocab["users"])}
    h_map = {h: i for i, h in enumerate(vocab["hosts"])}

    proc_file = lanl_path / "proc.txt.gz"
    if not proc_file.exists():
        proc_file = lanl_path / "proc.txt"

    # Accumulate per-hour counts keyed by (user_id, host_id) for Start events only.
    counts_by_day: dict[int, dict[tuple[int, int, int], int]] = {}
    total_lines = 0
    kept_starts = 0
    opener = gzip.open if proc_file.suffix == ".gz" else open
    with opener(proc_file, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            total_lines += 1
            parts = line.rstrip("\r\n").split(",")
            if len(parts) < 5 or parts[4] != "Start":
                continue
            ts = int(parts[0])
            day = ts // SECONDS_PER_DAY
            if max_days is not None and day >= max_days:
                break
            uid = u_map.get(parts[1])
            hid = h_map.get(parts[2])
            if uid is None or hid is None:
                continue
            hr_bin = ts // 3600
            d = counts_by_day.setdefault(day, {})
            key = (hr_bin, uid, hid)
            d[key] = d.get(key, 0) + 1
            kept_starts += 1

    proc_dir = out_path / "proc_hourly"
    proc_dir.mkdir(parents=True, exist_ok=True)
    for day, d in sorted(counts_by_day.items()):
        if not d:
            continue
        keys = list(d.keys())
        tbl = pa.table(
            {
                "hour_bin": pa.array([k[0] for k in keys], type=pa.int32()),
                "user_id": pa.array([k[1] for k in keys], type=pa.int32()),
                "host_id": pa.array([k[2] for k in keys], type=pa.int32()),
                "proc_starts": pa.array([d[k] for k in keys], type=pa.int32()),
            }
        )
        pq.write_table(tbl, proc_dir / f"proc_day_{day:02d}.parquet", compression="zstd", compression_level=6)

    meta = {
        "total_proc_lines": int(total_lines),
        "kept_aligned_starts": int(kept_starts),
        "days_written": len(counts_by_day),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_path / "lanl_proc_audit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
