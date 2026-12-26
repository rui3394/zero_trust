"""Unit tests for shared `OperationalCohortInferrer`, CERT bridge ablation, and LANL 2015 pipeline."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.data.cohorts import OperationalCohortInferrer, classify_account_syntax  # noqa: E402
from zt_engine.etl.lanl_adapter import (  # noqa: E402
    DEFAULT_TRAIN_END_SEC,
    DEFAULT_VAL_END_SEC,
    build_lanl_daily_parquets,
)
from zt_engine.schema import RoleTier  # noqa: E402


def test_operational_cohort_inferrer_is_causal_and_identifies_high_fanout_admins() -> None:
    """Layer-1 syntax + Layer-2 train-only fan-out/SVD GMM separates admins, machines, builtins, and cold-start."""
    assert classify_account_syntax("C123$@DOM1") == "machine"
    assert classify_account_syntax("SYSTEM@DOM1") == "builtin"
    assert classify_account_syntax("ANONYMOUS LOGON@C1") == "builtin"
    assert classify_account_syntax("U42@DOM1") == "user"

    rng = np.random.RandomState(42)
    rows = []
    # 38 regular single-host employees + 2 high-fanout ITAdmin-like accounts + 2 machine + 1 builtin
    for i in range(38):
        u = f"U{i:03d}@DOM1"
        for t in range(30):
            rows.append({"subject_id": u, "host_id": f"C{i:03d}", "hour_of_day": int(9 + (t % 8))})
    for a in range(2):
        u = f"ADMIN{a}@DOM1"
        for t in range(40):
            rows.append({"subject_id": u, "host_id": f"C{t % 25:03d}", "hour_of_day": int(t % 24)})
    for m in range(2):
        u = f"C{100 + m}$@DOM1"
        for t in range(20):
            rows.append({"subject_id": u, "host_id": "C001", "hour_of_day": int(t % 24)})
    rows.append({"subject_id": "SYSTEM@DOM1", "host_id": "C001", "hour_of_day": 3})

    train_df = pd.DataFrame(rows)
    inferrer = OperationalCohortInferrer(map_to_role_tiers=True, seed=42).fit(train_df)

    # High-fanout admins must map to ITAdmin; machines & builtins must map via Layer-1 syntax.
    assert inferrer.transform_subjects(np.array(["ADMIN0@DOM1", "ADMIN1@DOM1"])).tolist() == [
        RoleTier.IT_ADMIN.value,
        RoleTier.IT_ADMIN.value,
    ]
    assert inferrer.transform_subjects(np.array(["C100$@DOM1"]))[0] == RoleTier.FIELD_OPS.value
    assert inferrer.transform_subjects(np.array(["SYSTEM@DOM1"]))[0] == RoleTier.SUP.value

    # Unseen cold-start accounts map deterministically by Layer-1 syntax without peeking at test stats.
    unseen = inferrer.transform_subjects(np.array(["NEW_USER@DOM1", "NEW_HOST$@DOM1", "LOCAL SERVICE@C9"]))
    assert unseen.tolist() == [RoleTier.OTHER.value, RoleTier.FIELD_OPS.value, RoleTier.SUP.value]


def test_lanl_streaming_etl_and_eval_end_to_end_synthetic(tmp_path: Path) -> None:
    """Synthetic LANL 2015 stream verifies unfiltered ETL, zero Train/Val redteam leakage, and full evaluator."""
    lanl_dir = tmp_path / "lanl_raw"
    work_dir = tmp_path / "lanl_proc"
    out_dir = tmp_path / "lanl_out"
    lanl_dir.mkdir()

    rng = np.random.RandomState(7)
    auth_lines: list[str] = []
    rt_lines: list[str] = []

    # Generate 4 days of synthetic remote LogOn events across NTLM, Kerberos, Negotiate, Uxxx, Cxxx$, SYSTEM.
    users = [f"U{i}@DOM1" for i in range(25)] + ["C10$@DOM1", "C11$@DOM1", "SYSTEM@DOM1"]
    hosts = [f"C{i}" for i in range(30)]
    pkgs = ["Kerberos", "NTLM", "Negotiate", "?"]
    ltypes = ["Network", "Interactive", "Service"]

    # Train (0..126,000s) + Val (126,000..150,885s): benign routine traffic
    for ts in range(100, DEFAULT_VAL_END_SEC, 60):
        u_idx = int(rng.randint(0, len(users)))
        u = users[u_idx]
        sh = hosts[u_idx % 10]
        dh = hosts[(u_idx % 10) + 1] if u_idx < 23 else hosts[int(rng.randint(0, 20))]
        if sh == dh:
            dh = hosts[(u_idx + 2) % 20]
        pkg = pkgs[u_idx % len(pkgs)]
        lt = ltypes[u_idx % len(ltypes)]
        auth_lines.append(f"{ts},{u},{u},{sh},{dh},{pkg},{lt},LogOn,Success\n")
        # Include local self-logon & LogOff noise that ETL must skip cleanly
        if ts % 600 == 0:
            auth_lines.append(f"{ts},{u},{u},{sh},{sh},Kerberos,Interactive,LogOn,Success\n")
            auth_lines.append(f"{ts},{u},{u},{sh},{dh},Kerberos,Network,LogOff,Success\n")

    # Test (150,885s .. Day 3): benign + 8 injected redteam lateral movement events + 2 unseen users
    for ts in range(DEFAULT_VAL_END_SEC + 10, 4 * 86400, 120):
        u_idx = int(rng.randint(0, len(users) + 2))
        u = users[u_idx] if u_idx < len(users) else f"UNSEEN{u_idx}@DOM1"
        sh = hosts[u_idx % 10]
        dh = hosts[(u_idx % 10) + 1]
        auth_lines.append(f"{ts},{u},{u},{sh},{dh},Kerberos,Network,LogOn,Success\n")

    for k in range(8):
        ts = DEFAULT_VAL_END_SEC + 3600 + k * 600
        u = "U0@DOM1"
        sh = "C17"
        dh = f"C{22 + k}"  # never-visited rare destination hosts!
        auth_lines.append(f"{ts},{u},U1@DOM1,{sh},{dh},NTLM,Network,LogOn,Success\n")
        rt_lines.append(f"{ts},{u},{sh},{dh}\n")

    # Sort auth lines by timestamp (matches LANL chronological ordering)
    auth_lines.sort(key=lambda ln: int(ln.split(",", 1)[0]))
    with gzip.open(lanl_dir / "auth.txt.gz", "wt", encoding="utf-8") as fh:
        fh.writelines(auth_lines)
    with gzip.open(lanl_dir / "redteam.txt.gz", "wt", encoding="utf-8") as fh:
        fh.writelines(rt_lines)

    audit = build_lanl_daily_parquets(lanl_dir, work_dir)
    assert audit["redteam_before_val_end"] == 0
    assert audit["redteam_matched_events"] == 8
    assert audit["redteam_matched_unique"] == 8
    assert set(audit["auth_types"]) >= {"Kerberos", "NTLM", "Negotiate", "?"}  # zero NTLM-only filtering!

    sys.path.insert(0, str(ROOT / "scripts"))
    from run_lanl2015_eval import run_lanl_evaluation

    report = run_lanl_evaluation(work_dir, out_dir, seed=42)
    for m_name in ("pca", "isolation_forest", "autoencoder", "role_bucketed_if", "gids_lite", "rcad_frozen_41h", "rcad_online_causal"):
        assert m_name in report["methods"], m_name
        roc = report["methods"][m_name]["full_58d_dup_yes"]["roc_auc"]
        assert np.isfinite(roc) and roc > 0.5, (m_name, roc)
    # RCAD should strongly detect the lateral-movement credential-switch burst on unseen hosts.
    assert report["methods"]["rcad_frozen_41h"]["full_58d_dup_yes"]["roc_auc"] > 0.90
    assert (out_dir / "lanl2015_results_auth_only.md").exists()

    from run_lanl2015_graph_baselines import run_lanl_graph_baselines

    gnn_report = run_lanl_graph_baselines(work_dir, out_dir, epochs=2, seed=42)
    for m_name in ("euler_ndss22", "argus_auth_sp24", "vgrnn_neurips19", "pikachu_asiaccs22", "anomal_e_tifs22"):
        assert m_name in gnn_report["methods"], m_name
        roc = gnn_report["methods"][m_name]["full_58d_dup_yes"]["roc_auc"]
        assert np.isfinite(roc) and 0.0 <= roc <= 1.0, (m_name, roc)
    assert (out_dir / "lanl2015_full_comparison.md").exists()
