import csv
import os
import pandas as pd

SPEDIA_PATH = r"d:\project\zero_trust\datasets\spedia\logs_SPEDIA.csv"
ANSWERS_DIR = r"d:\project\zero_trust\datasets\cert_r5.2\answers"
OUT_PATH = r"d:\project\zero_trust\datasets\eda_summary.txt"


def trunc(val: object, max_len: int = 80) -> str:
    s = str(val).replace("\n", " ").replace("\r", " ")
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def inspect_spedia(lines: list[str]) -> None:
    lines.append("=" * 80)
    lines.append("1. SPEDIA DATASET (logs_SPEDIA.csv)")
    lines.append("=" * 80)
    df = pd.read_csv(SPEDIA_PATH, low_memory=False)
    lines.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")
    lines.append("\nColumns, Dtypes, Null Ratio, Unique Counts:")
    for col in df.columns:
        null_pct = df[col].isna().mean() * 100
        nunique = df[col].nunique(dropna=True)
        lines.append(
            f"  - {col:30s} | dtype={str(df[col].dtype):10s} | null={null_pct:6.2f}% | nunique={nunique}"
        )

    # Identify timestamp-like columns
    ts_cols = [c for c in df.columns if any(k in c.lower() for k in ("time", "date", "ts", "timestamp"))]
    if ts_cols:
        lines.append("\nTime Range:")
        for tc in ts_cols:
            parsed = pd.to_datetime(df[tc], errors="coerce")
            if parsed.notna().any():
                lines.append(f"  - {tc}: min={parsed.min()} | max={parsed.max()} | valid={parsed.notna().sum()}")
            else:
                lines.append(f"  - {tc}: min={df[tc].dropna().min()} | max={df[tc].dropna().max()} (raw)")

    # Key categorical columns & label distributions
    lines.append("\nKey Categorical / Label Distributions (Top 15):")
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        is_key = (
            nunique <= 50
            or any(
                k in col.lower()
                for k in (
                    "label", "malicious", "attack", "tactic", "technique", "mitre",
                    "scenario", "role", "user", "host", "ip", "proto", "event",
                    "action", "type", "cmd", "command", "service", "source", "class"
                )
            )
        )
        if is_key and col not in ts_cols:
            vc = df[col].value_counts(dropna=False).head(15)
            lines.append(f"  [{col}] (nunique={nunique}):")
            for k, v in vc.items():
                lines.append(f"    {trunc(k, 60):62s} : {v}")

    # Find label column to show 5 benign + 5 malicious rows
    label_col = None
    for cand in df.columns:
        if any(k in cand.lower() for k in ("label", "malicious", "is_attack", "attack", "insider", "class")):
            if df[cand].nunique(dropna=True) <= 20:
                label_col = cand
                break

    lines.append(f"\nDetected primary label column for row sampling: {label_col}")
    if label_col is not None:
        vc_lbl = df[label_col].value_counts(dropna=False)
        vals = vc_lbl.index.tolist()
        benign_vals = [v for v in vals if str(v).strip().lower() in ("0", "0.0", "false", "benign", "normal", "legitimate", "no")]
        if not benign_vals and len(vals) > 0:
            benign_vals = [vc_lbl.idxmax()]
        benign_df = df[df[label_col].isin(benign_vals)]
        mal_df = df[~df[label_col].isin(benign_vals)]

        lines.append("\nSample 5 Benign Rows (truncated):")
        for idx, row in benign_df.head(5).iterrows():
            formatted = {c: trunc(row[c], 50) for c in df.columns}
            lines.append(f"  Row {idx}: {formatted}")

        lines.append("\nSample 5 Malicious Rows (truncated):")
        for idx, row in mal_df.head(5).iterrows():
            formatted = {c: trunc(row[c], 50) for c in df.columns}
            lines.append(f"  Row {idx}: {formatted}")
    else:
        # Check Decoder_name / Level / User distribution in SPEDIA
        if "Decoder_name" in df.columns and "Level" in df.columns:
            lines.append("\nCross-tab Decoder_name x Level:")
            ct = pd.crosstab(df["Decoder_name"].fillna("NA"), df["Level"].fillna(-1))
            lines.append(ct.to_string())
        if "User" in df.columns and "Decoder_name" in df.columns:
            lines.append("\nTop Users by Decoder_name:")
            ct_u = pd.crosstab(df["User"].fillna("NA"), df["Decoder_name"].fillna("NA"))
            lines.append(ct_u.head(25).to_string())

        low_df = df[df["Level"].fillna(0) <= 3] if "Level" in df.columns else df.head(5)
        high_df = df[df["Level"].fillna(0) >= 7] if "Level" in df.columns else df.tail(5)
        lines.append("\nSample 5 Low-Severity / Background Rows (Level <= 3, truncated):")
        for idx, row in low_df.head(5).iterrows():
            formatted = {c: trunc(row[c], 45) for c in df.columns}
            lines.append(f"  Row {idx}: {formatted}")

        lines.append("\nSample 5 High-Severity / Alert Rows (Level >= 7, truncated):")
        for idx, row in high_df.head(5).iterrows():
            formatted = {c: trunc(row[c], 45) for c in df.columns}
            lines.append(f"  Row {idx}: {formatted}")


def inspect_cert_answers(lines: list[str]) -> None:
    lines.append("\n" + "=" * 80)
    lines.append("2. CERT r5.2 OFFICIAL ANSWERS (insiders.csv + r5.2-1..4)")
    lines.append("=" * 80)

    insiders_path = os.path.join(ANSWERS_DIR, "insiders.csv")
    ins_df = pd.read_csv(insiders_path)
    lines.append(f"insiders.csv total shape: {ins_df.shape}, columns: {ins_df.columns.tolist()}")
    r52_df = ins_df[ins_df["dataset"].astype(str).str.strip() == "5.2"]
    lines.append(f"r5.2 insider rows count: {len(r52_df)}")
    lines.append("\nr5.2 Breakdown by Scenario:")
    for sc, cnt in r52_df["scenario"].value_counts().sort_index().items():
        sub = r52_df[r52_df["scenario"] == sc]
        lines.append(
            f"  - Scenario {sc}: count={cnt} | start_min={sub['start'].min()} | end_max={sub['end'].max()}"
        )
    lines.append("\nSample r5.2 rows from insiders.csv (first 10):")
    for _, row in r52_df.head(10).iterrows():
        lines.append("  " + str(dict(row)))

    lines.append("\nScenario CSV Files & Verbatim Raw Event Formats:")
    for sc in ["r5.2-1", "r5.2-2", "r5.2-3", "r5.2-4"]:
        sc_dir = os.path.join(ANSWERS_DIR, sc)
        files = sorted(f for f in os.listdir(sc_dir) if f.endswith(".csv"))
        lines.append(f"\n[{sc}] Total CSV files: {len(files)}")
        seen_types: dict[str, list[tuple[int, str]]] = {}
        total_events = 0
        for fn in files:
            with open(os.path.join(sc_dir, fn), "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row:
                        continue
                    total_events += 1
                    etype = row[0].strip()
                    if etype not in seen_types:
                        seen_types[etype] = []
                    if len(seen_types[etype]) < 2:
                        raw_line = ",".join(trunc(x, 60) for x in row)
                        seen_types[etype].append((len(row), raw_line))
        lines.append(f"  Total malicious events across all {len(files)} files: {total_events}")
        lines.append("  Verbatim event types, column counts & sample rows:")
        for etype, samples in sorted(seen_types.items()):
            for ncols, sample_str in samples:
                lines.append(f"    - type={etype:8s} | cols={ncols:2d} | {sample_str}")


def main() -> None:
    lines: list[str] = []
    inspect_spedia(lines)
    inspect_cert_answers(lines)
    report = "\n".join(lines)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved EDA report to {OUT_PATH} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
