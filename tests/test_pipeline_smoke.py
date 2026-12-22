"""End-to-end smoke test of the MVP pipeline on a small synthetic corpus (seconds, not minutes).

Exercises every stage of `run_mvp` and of the replay demo - strict split, train-only fit, M3
training, validation calibration, the ablation tables, online latency / consistency, the SPEDIA
transfer settings and the 4-story replay - so that a late-stage regression fails here instead of
after a 20-minute real-data run.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zt_engine.etl.build_parquet import CERT_KEY, SPEDIA_KEY, _encode  # noqa: E402

ACTIONS = ["Logon", "Logoff", "Login_Fail", "File_Read", "File_Write", "Cmd_Exec", "Net_Access", "Device_Event"]
ROLES = ["ITAdmin", "Sup", "Engineer", "LineWorker", "FieldOps", "Other"]
DOMAINS = ["2 - ResearchAndEngineering", "3 - Manufacturing", "1 - Adminstration", "5 - SalesAndMarketing", "SPEDIA_AccessibleHost", "SPEDIA_InternalServer"]


def _cert_frame(n_users: int = 10, n_events: int = 90, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for user in range(n_users):
        for i in range(n_events):
            malicious = rng.rand() < 0.03 and i > 60  # a few late positives (validation + test)
            role = ROLES[user % len(ROLES)]
            action = "File_Read" if malicious else str(rng.choice(ACTIONS[:5] + ["Device_Event"], p=[0.25, 0.25, 0.02, 0.24, 0.16, 0.08]))
            rows.append(
                {
                    "timestamp": pd.Timestamp("2010-01-04 08:00") + pd.Timedelta(hours=137 * i + 3 * user),
                    "subject_id": f"U{user:03d}", "subject_role_tier": role, "subject_domain": DOMAINS[user % 3],
                    "host_id": "PC-0001" if malicious else f"PC-{user:04d}", "is_own_host": pd.NA,
                    "asset_id": f"removable|{DOMAINS[user % 3]}|doc", "asset_sensitivity": int(rng.choice([1, 2, 3])),
                    "action_canonical": action, "exfil_channel_flag": action == "File_Write",
                    "device_alert_level": 0.0, "cross_domain_flag": False, "source_type": "file",
                    "subject_supervisor_id": "", "subject_ldap_active": True, "usb_mounted": False, "removable_exe_write": False,
                    "event_seq": len(rows), "eval_is_decoy_hit": False, "eval_is_insider_window": malicious,
                    "eval_is_itadmin": role == "ITAdmin", "eval_is_malicious_event": malicious, "eval_is_sup_pc": False,
                    "eval_scenario_id": int(rng.choice([1, 2, 3, 4])) if malicious else 0,
                }
            )
    return pd.DataFrame(rows)


def _spedia_frame(n: int = 400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    attacker = rng.rand(n) < 0.2
    simulation = ~attacker
    level = np.where(attacker, rng.choice([3, 5, 12], n), -1).astype("int8")
    high_risk = attacker & (rng.rand(n) < 0.5)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-03-06", periods=n, freq="10min"),
            "subject_id": np.where(attacker, "root", "irene"), "subject_role_tier": np.where(attacker, "ITAdmin", "Engineer"),
            "subject_domain": "SPEDIA_AccessibleHost", "host_id": [f"SPEDIA_H{i % 6:03d}" for i in range(n)], "source_type": "spedia",
            "asset_id": np.where(high_risk, "cmd:nc", "url:x.com"), "action_canonical": np.where(high_risk, "Cmd_Exec", "Net_Access"),
            "asset_sensitivity": 3, "exfil_channel_flag": high_risk, "eval_is_simulation": simulation, "eval_is_attacker_host": attacker,
            "eval_wazuh_level": level, "eval_is_high_risk_cmd": high_risk, "eval_is_system_tamper": False,
            "eval_high_conf_malicious": attacker, "eval_all_alert_ge7": level >= 7, "device_alert_level": np.clip((level - 2.0) / 10.0, 0, 1).astype("float32"),
            "usb_mounted": False, "subject_supervisor_id": "", "subject_ldap_active": True, "cross_domain_flag": False,
            "is_own_host": pd.NA,
        }
    )


def build_corpus(base: Path) -> Path:
    """Synthetic CERT + SPEDIA corpus and a small config under `base` (shared with the switch tests)."""
    proc = base / "data" / "processed"
    proc.mkdir(parents=True)
    cert, spedia = _cert_frame(), _spedia_frame()
    cert = cert.sort_values(["subject_id", "timestamp"]).reset_index(drop=True)
    cert["event_seq"] = np.arange(len(cert), dtype=np.int32)
    vocab = {
        "version": 1,
        "enums": {
            "subject_role_tier": ROLES, "action_canonical": ACTIONS, "subject_domain": DOMAINS,
        },
        "datasets": {
            CERT_KEY: {c: sorted(set(cert[c].astype(str))) for c in ("subject_id", "host_id", "asset_id", "source_type")},
            SPEDIA_KEY: {c: sorted(set(spedia[c].astype(str))) for c in ("subject_id", "host_id", "asset_id", "source_type")},
        },
    }
    (proc / "vocab_and_maps.json").write_text(json.dumps(vocab), encoding="utf-8")
    _encode(cert, CERT_KEY, vocab).to_parquet(proc / "cert.parquet", index=False)
    _encode(cert, CERT_KEY, vocab).to_parquet(proc / "cert_full.parquet", index=False)
    _encode(spedia, SPEDIA_KEY, vocab).to_parquet(proc / "spedia.parquet", index=False)
    config = yaml.safe_load((ROOT / "configs" / "mvp_local_cpu.yaml").read_text(encoding="utf-8"))
    config["processed_data"] = {"cert_parquet": "data/processed/cert.parquet", "cert_full_parquet": "data/processed/cert_full.parquet",
                                "spedia_parquet": "data/processed/spedia.parquet", "vocab_maps_json": "data/processed/vocab_and_maps.json",
                                "etl_audit_json": "data/processed/etl_audit_report.json"}
    config["models"]["m3_behavior"].update({"epochs": 2, "batch_size": 8, "steps_per_epoch": 6, "samples_per_epoch": None, "window_size": 8, "hidden_dim": 8})
    config["outputs"] = {"dir": "outputs/smoke", "checkpoints_dir": "checkpoints/smoke"}
    config["split"]["unseen_user_ratio"] = 0.2
    (base / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return base


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    return build_corpus(tmp_path_factory.mktemp("corpus"))


def test_prepare_cert_full_mode_handles_dropped_post_test_rows() -> None:
    """Full-stream mode (`topology_source=None`) must stay contiguous when post-test rows are dropped."""
    from zt_engine.pipeline import load_config, prepare_cert

    df = _cert_frame(n_users=10, n_events=90, seed=7)
    # Interleave a few post-test rows in the middle so filtering creates non-contiguous indices.
    df.loc[df.index[::17], "timestamp"] = pd.Timestamp("2011-06-02 10:00:00")
    cfg = load_config(ROOT / "configs" / "colab_t4_full.yaml")
    cfg["split"]["unseen_user_ratio"] = 0.2
    prepared = prepare_cert(df, cfg, topology_source=None)
    assert prepared.dropped_after_test_window > 0
    assert list(prepared.ctx.index) == list(range(len(prepared.ctx)))
    expected = len(prepared.splits.train) - (
        int(prepared.splits.train["eval_is_malicious_event"].sum()) if cfg["training"]["purge_train_malicious"] else 0
    )
    assert int(prepared.loss_mask.sum()) == expected


def test_run_mvp_end_to_end_on_synthetic_corpus(corpus: Path) -> None:
    from zt_engine.pipeline import run_mvp

    results = run_mvp(corpus / "config.yaml", base_dir=corpus)
    for key in ("test", "val", "test_policy_guard_off", "ablation_a_cert_test_modules", "ablation_b_purge_train_malicious",
                "zero_shot_cert_to_spedia", "latency", "fusion", "own_host_readonly_guard", "per_scenario"):
        assert key in results, key
    assert set(results["ablation_a_cert_test_modules"]) == {"m1_identity", "m2_device", "m3_behavior", "m4_permission", "m5_context", "m6_joint",
                                                            "Fusion_noGate", "HardGates_only", "Full_System"}
    transfer = results["zero_shot_cert_to_spedia"]["transfer_settings"]
    assert {"strict_zero_shot", "unsupervised_target_adapted", "few_shot_0.01", "few_shot_0.05"} <= set(transfer)
    consistency = results["latency"]["consistency_online_vs_batch"]
    assert consistency["rows"] > 0 and consistency["max_abs_diff_fused"] < 1e-5, consistency
    assert results["latency"]["single_request_samples"] > 0
    written = corpus / "outputs" / "smoke"
    assert (written / "mvp_metrics.json").exists() and (written / "mvp_summary.md").exists()
    assert "Ablation A" in (written / "mvp_summary.md").read_text(encoding="utf-8")

    # The persisted per-event test scores reproduce every reported test-row metric without the
    # stream: the significance tables are computed from this file and nothing else.
    from zt_engine.eval.metrics import compute_low_fpr_metrics
    from zt_engine.eval.statistics import KEY_COLUMNS, load_run_scores, significance_report

    scores = pd.read_parquet(written / "test_scores_t01.parquet")
    assert list(scores.columns[: len(KEY_COLUMNS)]) == list(KEY_COLUMNS) and len(scores) == results["test"]["events"]
    y = scores["malicious"].to_numpy(dtype=bool)
    assert compute_low_fpr_metrics(y, scores["risk_rank"].to_numpy()) == {
        k: v for k, v in results["test"]["malicious_event"].items() if k != "blocked_at_operating_point"
    }
    assert int(scores["blocked"].sum()) == results["test_decisions"]["BLOCK"]
    # Every Table A row is recomputable from the file: a channel's risk is `1 - trust`.
    risks = {
        **{name: 1.0 - scores[name].to_numpy(dtype=float) for name in results["active_models"]},
        "Fusion_noGate": 1.0 - scores["trust_ungated"].to_numpy(dtype=float),
        "HardGates_only": scores["hard_gated"].to_numpy(dtype=float),
        "Full_System": scores["risk_rank"].to_numpy(),
    }
    for name, row in results["ablation_a_cert_test_modules"].items():
        assert {k: v for k, v in compute_low_fpr_metrics(y, risks[name]).items() if k in row} == row, name
    rival = scores[list(KEY_COLUMNS)].assign(score=np.random.RandomState(0).permutation(scores["risk_rank"].to_numpy()))
    rival.to_parquet(written / "test_scores_rival.parquet", index=False)
    frame = load_run_scores(written, {"t01": ("test_scores_t01.parquet", "risk_rank"), "rival": ("test_scores_rival.parquet", "score")})
    report = significance_report(frame, reference="t01", n_resamples=20)
    assert report["point"]["t01"]["roc_auc"] == results["test"]["malicious_event"]["roc_auc"]
    assert set(report["delong_roc"]) == {"rival"} and 0.0 <= report["delong_roc"]["rival"]["p"] <= 1.0


def test_replay_demo_runs_on_the_synthetic_corpus(corpus: Path) -> None:
    from zt_engine.demo import run_stories, summarize, write_outputs
    from zt_engine.pipeline import TrustPipeline

    config = yaml.safe_load((corpus / "config.yaml").read_text(encoding="utf-8"))
    ckpt = corpus / config["outputs"]["checkpoints_dir"]
    pipe = TrustPipeline.load(ckpt / "trust_pipeline.pt")
    result = run_stories(pipe, pd.read_parquet(ckpt / "replay_context.parquet"), pd.read_parquet(ckpt / "replay_spedia_scored.parquet"))
    assert set(result["steps"]) == {"story_1", "story_2", "story_3", "story_4a", "story_4b"}
    assert write_outputs(result, corpus / config["outputs"]["dir"])["summary_md"].exists()
    assert isinstance(summarize(result), dict)
