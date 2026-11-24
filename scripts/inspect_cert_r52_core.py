import os
from collections import Counter, defaultdict
import pandas as pd

BASE_DIR = r"d:\project\zero_trust\datasets\cert_r5.2"
OUT_PATH = r"d:\project\zero_trust\datasets\cert_r52_eda.txt"


def inspect_ldap_and_insiders(lines: list[str]) -> tuple[dict[str, str], dict[str, set[str]]]:
    lines.append("=" * 80)
    lines.append("1. LDAP ORGANIZATION & ROLE TREE ANALYSIS + 99 INSIDERS CROSS-JOIN")
    lines.append("=" * 80)

    ldap_start = pd.read_csv(os.path.join(BASE_DIR, "LDAP", "2009-12.csv"))
    ldap_end = pd.read_csv(os.path.join(BASE_DIR, "LDAP", "2011-05.csv"))

    start_users = set(ldap_start["user_id"])
    end_users = set(ldap_end["user_id"])
    departed = start_users - end_users
    lines.append(f"2009-12.csv employees: {len(ldap_start)} | 2011-05.csv employees: {len(ldap_end)} | departed: {len(departed)}")
    lines.append(f"Non-null projects count (2009-12): {ldap_start['projects'].notna().sum()}")

    for col in ["business_unit", "functional_unit"]:
        lines.append(f"\n[{col}] distribution:")
        for k, v in ldap_start[col].value_counts(dropna=False).items():
            lines.append(f"  {str(k):40s} : {v}")

    lines.append("\n[department] top 20:")
    for k, v in ldap_start["department"].value_counts(dropna=False).head(20).items():
        lines.append(f"  {str(k):40s} : {v}")

    lines.append(f"\n[role] all unique roles ({ldap_start['role'].nunique()}):")
    for k, v in ldap_start["role"].value_counts(dropna=False).items():
        lines.append(f"  {str(k):40s} : {v}")

    # Supervisor coverage & org tree depth
    name_to_uid = dict(zip(ldap_start["employee_name"], ldap_start["user_id"]))
    uid_to_sup_uid: dict[str, str] = {}
    missing_sup = 0
    unmatched_sup = 0
    for _, r in ldap_start.iterrows():
        sup_name = r["supervisor"]
        if pd.isna(sup_name) or str(sup_name).strip() == "":
            missing_sup += 1
        elif sup_name in name_to_uid:
            uid_to_sup_uid[r["user_id"]] = name_to_uid[sup_name]
        else:
            unmatched_sup += 1

    depths = []
    for uid in ldap_start["user_id"]:
        cur = uid
        d = 0
        seen = {cur}
        while cur in uid_to_sup_uid and uid_to_sup_uid[cur] not in seen:
            cur = uid_to_sup_uid[cur]
            seen.add(cur)
            d += 1
        depths.append(d)
    lines.append(
        f"\nSupervisor mapping: matched={len(uid_to_sup_uid)}, missing_root={missing_sup}, unmatched={unmatched_sup}, "
        f"max_tree_depth={max(depths)}, depth_dist={dict(sorted(Counter(depths).items()))}"
    )

    # Specific target roles breakdown
    lines.append("\nKey Target Roles x functional_unit:")
    mask = (
        ldap_start["role"].isin(["ITAdmin", "ProductionLineWorker", "Technician"])
        | ldap_start["role"].str.contains("Engineer", case=False, na=False)
    )
    ct_roles = pd.crosstab(ldap_start.loc[mask, "role"], ldap_start.loc[mask, "functional_unit"].fillna("NA"))
    lines.append(ct_roles.to_string())

    # Critical Cross-Join: 99 insiders x LDAP
    ins = pd.read_csv(os.path.join(BASE_DIR, "answers", "insiders.csv"))
    ins52 = ins[ins["dataset"].astype(str).str.strip() == "5.2"].copy()
    merged = ins52.merge(ldap_start, left_on="user", right_on="user_id", how="left")
    lines.append(f"\n99 Insiders joined with LDAP (matched={merged['user_id'].notna().sum()}/{len(ins52)}):")
    lines.append("\nCross-tab scenario x functional_unit:")
    lines.append(pd.crosstab(merged["scenario"], merged["functional_unit"].fillna("NA")).to_string())
    lines.append("\nCross-tab scenario x role:")
    lines.append(pd.crosstab(merged["scenario"], merged["role"].fillna("NA")).to_string())
    lines.append("\nCross-tab scenario x department:")
    lines.append(pd.crosstab(merged["scenario"], merged["department"].fillna("NA")).to_string())

    # Build insider map & supervisor map for later sections
    insider_scenarios = dict(zip(ins52["user"], ins52["scenario"]))
    sup_map: dict[str, set[str]] = defaultdict(set)
    for uid, sup in uid_to_sup_uid.items():
        sup_map[uid].add(sup)
    return insider_scenarios, sup_map, uid_to_sup_uid


def inspect_decoy(lines: list[str]) -> set[tuple[str, str]]:
    lines.append("\n" + "=" * 80)
    lines.append("2. DECOY_FILE.CSV")
    lines.append("=" * 80)
    df = pd.read_csv(os.path.join(BASE_DIR, "decoy_file.csv"))
    exts = df["decoy_filename"].str.rsplit(".", n=1).str[-1].str.lower().value_counts()
    lines.append(
        f"Total rows: {len(df)} | unique decoy_filename: {df['decoy_filename'].nunique()} | unique pc: {df['pc'].nunique()}"
    )
    lines.append(f"Extensions: {dict(exts)}")
    return set(zip(df["decoy_filename"].str.lower(), df["pc"]))


def inspect_logon(lines: list[str], insider_scenarios: dict[str, int], uid_to_sup_uid: dict[str, str]) -> tuple[dict[str, str], set[str]]:
    lines.append("\n" + "=" * 80)
    lines.append("3. LOGON.CSV (CHUNKED)")
    lines.append("=" * 80)
    path = os.path.join(BASE_DIR, "logon.csv")
    total_rows = 0
    min_dt, max_dt = None, None
    act_counts = Counter()
    users_set: set[str] = set()
    pc_users: dict[str, set[str]] = defaultdict(set)
    user_pc_counts: dict[str, Counter] = defaultdict(Counter)

    # First pass: counts, min/max date, user_pc_counts, pc_users
    for chunk in pd.read_csv(path, chunksize=200_000, usecols=["date", "user", "pc", "activity"]):
        total_rows += len(chunk)
        c_min, c_max = chunk["date"].min(), chunk["date"].max()
        min_dt = c_min if min_dt is None or c_min < min_dt else min_dt
        max_dt = c_max if max_dt is None or c_max > max_dt else max_dt
        act_counts.update(chunk["activity"].value_counts().to_dict())
        users_set.update(chunk["user"].unique())
        grp = chunk.groupby(["user", "pc"]).size()
        for (u, p), cnt in grp.items():
            user_pc_counts[u][p] += int(cnt)
            pc_users[p].add(u)

    shared_pcs = {p for p, us in pc_users.items() if len(us) >= 5}
    assigned_pc = {u: cnts.most_common(1)[0][0] for u, cnts in user_pc_counts.items()}
    lines.append(
        f"Total rows: {total_rows} | unique users: {len(users_set)} | unique pcs: {len(pc_users)} | shared_pcs(>=5 users): {len(shared_pcs)}"
    )
    lines.append(f"Date range (lex min/max): {min_dt} .. {max_dt}")
    lines.append(f"Activity counts: {dict(act_counts)}")

    # Compute cross-PC and supervisor-PC logons
    stats = defaultdict(lambda: {"logons": 0, "cross_pc": 0, "sup_pc": 0, "users_with_cross": set()})
    for chunk in pd.read_csv(path, chunksize=200_000, usecols=["user", "pc", "activity"]):
        lg = chunk[chunk["activity"] == "Logon"]
        for u, p in zip(lg["user"], lg["pc"]):
            grp_key = f"Scenario_{insider_scenarios[u]}" if u in insider_scenarios else "Benign"
            stats[grp_key]["logons"] += 1
            is_shared = p in shared_pcs
            if p != assigned_pc.get(u) and not is_shared:
                stats[grp_key]["cross_pc"] += 1
                stats[grp_key]["users_with_cross"].add(u)
            sup_uid = uid_to_sup_uid.get(u)
            if sup_uid and p == assigned_pc.get(sup_uid):
                stats[grp_key]["sup_pc"] += 1

    lines.append("\nCross-PC & Supervisor-PC Logon Comparison (Benign vs Insiders by Scenario):")
    for k in sorted(stats.keys()):
        st = stats[k]
        pct = (st["cross_pc"] / st["logons"] * 100) if st["logons"] else 0.0
        lines.append(
            f"  {k:12s} | logons={st['logons']:7d} | cross_non_shared={st['cross_pc']:6d} ({pct:5.2f}%) "
            f"| sup_pc={st['sup_pc']:4d} | distinct_users_cross={len(st['users_with_cross'])}"
        )
    return assigned_pc, shared_pcs


def inspect_device(lines: list[str]) -> None:
    lines.append("\n" + "=" * 80)
    lines.append("4. DEVICE.CSV (CHUNKED)")
    lines.append("=" * 80)
    path = os.path.join(BASE_DIR, "device.csv")
    total_rows = 0
    min_dt, max_dt = None, None
    act_counts = Counter()
    usb_users: set[str] = set()
    ft_non_null = 0
    ft_samples: list[str] = []

    for chunk in pd.read_csv(path, chunksize=200_000, usecols=["date", "user", "file_tree", "activity"]):
        total_rows += len(chunk)
        c_min, c_max = chunk["date"].min(), chunk["date"].max()
        min_dt = c_min if min_dt is None or c_min < min_dt else min_dt
        max_dt = c_max if max_dt is None or c_max > max_dt else max_dt
        act_counts.update(chunk["activity"].value_counts().to_dict())
        usb_users.update(chunk["user"].unique())
        non_na = chunk["file_tree"].dropna()
        ft_non_null += len(non_na)
        if len(ft_samples) < 3 and len(non_na) > 0:
            for s in non_na.head(3 - len(ft_samples)):
                ft_samples.append(str(s))

    lines.append(f"Total rows: {total_rows} | unique USB users: {len(usb_users)} | file_tree non-null: {ft_non_null}")
    lines.append(f"Date range (lex min/max): {min_dt} .. {max_dt}")
    lines.append(f"Activity counts: {dict(act_counts)}")
    lines.append("Sample file_tree values:")
    for s in ft_samples:
        lines.append(f"  - {s[:120]}")


def inspect_file(lines: list[str], insider_scenarios: dict[str, int], decoy_pairs: set[tuple[str, str]]) -> None:
    lines.append("\n" + "=" * 80)
    lines.append("5. FILE.CSV (CHUNKED)")
    lines.append("=" * 80)
    path = os.path.join(BASE_DIR, "file.csv")
    cols = ["id", "date", "user", "pc", "filename", "activity", "to_removable_media", "from_removable_media"]
    total_rows = 0
    min_dt, max_dt = None, None
    act_counts = Counter()
    rem_crosstab = Counter()
    drive_counts = Counter()
    ext_counts = Counter()
    decoy_hits = Counter()

    for chunk in pd.read_csv(path, chunksize=200_000, usecols=cols):
        total_rows += len(chunk)
        c_min, c_max = chunk["date"].min(), chunk["date"].max()
        min_dt = c_min if min_dt is None or c_min < min_dt else min_dt
        max_dt = c_max if max_dt is None or c_max > max_dt else max_dt
        act_counts.update(chunk["activity"].value_counts(dropna=False).to_dict())

        for t, f in zip(chunk["to_removable_media"], chunk["from_removable_media"]):
            rem_crosstab[(str(t), str(f))] += 1

        fn_lower = chunk["filename"].astype(str).str.lower()
        drives = fn_lower.str.slice(0, 3)
        for d, cnt in drives.value_counts().items():
            key = d if d in ("c:\\", "r:\\") else "other"
            drive_counts[key] += int(cnt)
        exts = fn_lower.str.rsplit(".", n=1).str[-1]
        for e, cnt in exts.value_counts().items():
            ext_counts[e] += int(cnt)

        for u, p, fn in zip(chunk["user"], chunk["pc"], fn_lower):
            if (fn, p) in decoy_pairs:
                grp_key = f"Scenario_{insider_scenarios[u]}" if u in insider_scenarios else "Benign"
                decoy_hits[grp_key] += 1

    lines.append(f"Total rows: {total_rows}")
    lines.append(f"Date range (lex min/max): {min_dt} .. {max_dt}")
    lines.append(f"Activity counts: {dict(act_counts)}")
    lines.append("Cross-tab (to_removable_media, from_removable_media):")
    for k, v in sorted(rem_crosstab.items()):
        lines.append(f"  {k}: {v}")
    lines.append(f"Drive prefix counts: {dict(drive_counts)}")
    lines.append(f"Top 15 extensions: {dict(ext_counts.most_common(15))}")
    lines.append(f"Decoy file hits by group: {dict(decoy_hits)}")


def main() -> None:
    lines: list[str] = []
    insider_scenarios, _, uid_to_sup_uid = inspect_ldap_and_insiders(lines)
    decoy_pairs = inspect_decoy(lines)
    inspect_logon(lines, insider_scenarios, uid_to_sup_uid)
    inspect_device(lines)
    inspect_file(lines, insider_scenarios, decoy_pairs)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved CERT r5.2 EDA report to {OUT_PATH} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
