"""Unit tests for RCAD paper upgrades: bug fixes, tail_pool fusion, strong baselines, M3 backbones, Day-1 eval, and configs."""

from __future__ import annotations

import subprocess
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


def _small_config() -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "paper_rcad_r52.yaml").read_text(encoding="utf-8"))
    cfg["project"]["device"] = "cpu"
    cfg["split"]["unseen_user_ratio"] = 0.20
    cfg["models"]["m3_behavior"].update(
        {"epochs": 2, "batch_size": 16, "steps_per_epoch": 6, "samples_per_epoch": None, "window_size": 12, "hidden_dim": 16}
    )
    cfg["models"]["m5_context"]["max_samples"] = 256
    cfg["models"]["m6_joint"].update({"n_raw_trees": 16, "n_proj_groups": 2, "trees_per_proj": 4, "max_samples": 256})
    return cfg


def _synthetic_cert_stream(n_users: int = 12, n_events: int = 80, seed: int = 11) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    roles = ["ITAdmin", "Sup", "Engineer", "LineWorker", "FieldOps", "Other"]
    actions = ["Logon", "Logoff", "File_Read", "File_Write", "Device_Event"]
    domains = ["2 - ResearchAndEngineering", "3 - Manufacturing", "5 - SalesAndMarketing"]
    rows = []
    for u in range(n_users):
        role = roles[u % len(roles)]
        dom = domains[u % len(domains)]
        for i in range(n_events):
            ts = pd.Timestamp("2010-01-04 08:00:00") + pd.Timedelta(hours=150 * i + 2 * u)
            mal = (i >= 55) and (rng.rand() < 0.06)
            act = "File_Write" if mal else str(rng.choice(actions, p=[0.28, 0.24, 0.22, 0.16, 0.10]))
            host = "PC-0001" if (mal and u != 1) else f"PC-{u:04d}"
            is_decoy = (act == "File_Read") and (i % 19 == 0)
            asset = f"decoy|{dom}|docx" if is_decoy else f"local|{dom}|docx"
            sens = 1 if (is_decoy or dom.startswith("2 -")) else (2 if dom.startswith("3 -") else 3)
            rows.append(
                {
                    "timestamp": ts,
                    "subject_id": f"U{u:03d}",
                    "subject_role_tier": role,
                    "subject_domain": dom,
                    "host_id": host,
                    "is_own_host": pd.NA,
                    "asset_id": asset,
                    "asset_sensitivity": sens,
                    "action_canonical": act,
                    "exfil_channel_flag": bool(act == "File_Write" and rng.rand() < 0.35),
                    "device_alert_level": 0.0,
                    "cross_domain_flag": False,
                    "source_type": "file" if act.startswith("File") else ("device" if act == "Device_Event" else "logon"),
                    "subject_supervisor_id": "U001" if role == "Engineer" else "",
                    "subject_ldap_active": not (mal and rng.rand() < 0.25),
                    "usb_mounted": bool(act == "Device_Event" or (mal and rng.rand() < 0.5)),
                    "removable_exe_write": bool(mal and act == "File_Write" and rng.rand() < 0.3),
                    "event_seq": len(rows),
                    "eval_is_decoy_hit": is_decoy,
                    "eval_is_insider_window": mal,
                    "eval_is_itadmin": role == "ITAdmin",
                    "eval_is_malicious_event": mal,
                    "eval_is_sup_pc": False,
                    "eval_scenario_id": int(rng.choice([1, 2, 3, 4])) if mal else 0,
                }
            )
    return pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- Task 1: 3 Bug Fixes
def test_render_baseline_pre_exfil_numerator_matches_rate() -> None:
    """Task 1.1: `Pre-Exfil Insiders` uses `pre_exfil_detected` strictly (never `insiders_detected`)."""
    from zt_engine.eval.baselines import render_baseline_comparison_md

    dummy_slice = {
        "roc_auc": 0.9,
        "pr_auc": 0.5,
        "recall_at_fpr_0.001": 0.1,
        "recall_at_fpr_0.005": 0.2,
        "recall_at_fpr_0.01": 0.3,
        "recall_at_fpr_0.05": 0.6,
        "blocked_at_operating_point": {"recall": 0.3, "fpr": 0.01},
    }
    results = {
        "m_explicit": {
            "display_name": "ExplicitPreExfil",
            "test": dummy_slice,
            "test_seen_users": dummy_slice,
            "test_unseen_users_cold_start": dummy_slice,
            "test_false_block_rates": {"benign_itadmin_cross_host_logon": {"false_block_rate": 0.0}},
            "per_scenario": {"scenario_1": {"event_recall": 0.5}},
            "pre_exfiltration_lead_time": {
                "overall": {
                    "insiders_in_test": 4,
                    "insiders_detected": 2,
                    "pre_exfil_detected": 1,
                    "pre_exfil_rate": 0.25,
                    "median_lead_time_before_end_hours": 12.0,
                }
            },
        },
        "m_fallback": {
            "display_name": "FallbackPreExfil",
            "test": dummy_slice,
            "test_seen_users": dummy_slice,
            "test_unseen_users_cold_start": dummy_slice,
            "test_false_block_rates": {"benign_itadmin_cross_host_logon": {"false_block_rate": 0.0}},
            "per_scenario": {"scenario_1": {"event_recall": 0.5}},
            "pre_exfiltration_lead_time": {
                "overall": {
                    "insiders_in_test": 4,
                    "insiders_detected": 3,
                    "pre_exfil_rate": 0.25,
                    "median_lead_time_before_end_hours": 10.0,
                }
            },
        },
    }
    md = render_baseline_comparison_md(results)
    assert "| ExplicitPreExfil |" in md and "1/4 (25.00%)" in md
    assert "2/4 (25.00%)" not in md
    assert "| FallbackPreExfil |" in md and "3/4 (25.00%)" not in md


def test_build_ldap_lookup_no_future_backfill_for_pre_hire_months() -> None:
    """Task 1.2: pre-hire months stay inactive with Unknown/empty attrs (strictly causal ffill only)."""
    from zt_engine.etl.cert_adapter import UNKNOWN_DOMAIN, attach_point_in_time_ldap, build_ldap_lookup

    ldap = pd.DataFrame(
        [
            {"month_idx": 2010 * 12 + 1, "user_id": "OLD1", "role": "ITAdmin", "functional_unit": "1 - Adminstration", "department": "IT", "supervisor_id": ""},
            {"month_idx": 2010 * 12 + 3, "user_id": "OLD1", "role": "ITAdmin", "functional_unit": "1 - Adminstration", "department": "IT", "supervisor_id": ""},
            # NEW1 first appears in month 3 (2010-03): month 1 must NOT backfill from month 3!
            {"month_idx": 2010 * 12 + 3, "user_id": "NEW1", "role": "Engineer", "functional_unit": "2 - ResearchAndEngineering", "department": "R&D", "supervisor_id": "OLD1"},
            {"month_idx": 2010 * 12 + 4, "user_id": "OLD1", "role": "ITAdmin", "functional_unit": "1 - Adminstration", "department": "IT", "supervisor_id": ""},
        ]
    )
    grid = build_ldap_lookup(ldap)
    pre_hire = grid[(grid["user_id"] == "NEW1") & (grid["month_idx"] == 2010 * 12 + 1)].iloc[0]
    assert bool(pre_hire["ldap_active"]) is False
    assert pre_hire["functional_unit"] == UNKNOWN_DOMAIN
    assert pre_hire["role"] == "" and pre_hire["supervisor_id"] == ""

    # After hire (month 4, departed from roster): causal ffill carries month 3 attributes forward, ldap_active=False.
    post_dep = grid[(grid["user_id"] == "NEW1") & (grid["month_idx"] == 2010 * 12 + 4)].iloc[0]
    assert bool(post_dep["ldap_active"]) is False
    assert post_dep["functional_unit"] == "2 - ResearchAndEngineering"
    assert post_dep["role"] == "Engineer" and post_dep["supervisor_id"] == "OLD1"

    events = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2010-01-15 09:00:00", "2010-03-15 09:00:00"]),
            "subject_id": ["NEW1", "NEW1"],
        }
    )
    attached = attach_point_in_time_ldap(events, grid)
    assert attached["subject_ldap_active"].tolist() == [False, True]
    assert attached["subject_domain"].tolist() == [UNKNOWN_DOMAIN, "2 - ResearchAndEngineering"]
    assert attached["subject_role_tier"].tolist() == ["Other", "Engineer"]
    assert attached["subject_supervisor_id"].tolist() == ["", "OLD1"]


def test_canary_metadata_toggle_etl_and_prepare_cert(tmp_path: Path) -> None:
    """Task 1.3: `use_canary_metadata=False` scrubs decoy tokens/sensitivity in both ETL and `prepare_cert`."""
    from tests.test_cert_r62_adapter import _mini_release
    from zt_engine.etl.cert_adapter import iter_cert_canonical_chunks
    from zt_engine.pipeline import prepare_cert

    rel = _mini_release(tmp_path)
    df_on = pd.concat(list(iter_cert_canonical_chunks(rel, dataset_tag="6.2", use_canary_metadata=True)), ignore_index=True)
    df_off = pd.concat(list(iter_cert_canonical_chunks(rel, dataset_tag="6.2", use_canary_metadata=False)), ignore_index=True)

    decoy_on = df_on[df_on["eval_is_decoy_hit"]]
    decoy_off = df_off[df_off["eval_is_decoy_hit"]]
    assert len(decoy_on) == 1 and len(decoy_off) == 1
    assert str(decoy_on["asset_id"].iloc[0]).startswith("decoy|") and int(decoy_on["asset_sensitivity"].iloc[0]) == 1
    assert str(decoy_off["asset_id"].iloc[0]).startswith("local|") and int(decoy_off["asset_sensitivity"].iloc[0]) == 3

    # Also verify scrubbing pre-built Parquet frames inside `prepare_cert(..., use_canary_metadata=False)`.
    raw = _synthetic_cert_stream()
    assert raw["asset_id"].astype(str).str.startswith("decoy|").any()
    cfg = _small_config()
    cfg["context"]["use_canary_metadata"] = False
    prep_off = prepare_cert(raw, cfg)
    assert not prep_off.ctx["asset_id"].astype(str).str.startswith("decoy|").any()
    # Sales decoy rows must be C3 (3), not C1 (1), while `eval_is_decoy_hit` is preserved for evaluation.
    sales_decoy = prep_off.ctx[prep_off.ctx["eval_is_decoy_hit"] & (prep_off.ctx["subject_domain"] == "5 - SalesAndMarketing")]
    assert len(sales_decoy) > 0 and (sales_decoy["asset_sensitivity"] == 3).all()


# --------------------------------------------------------------------------- Task 2: tail_pool Fusion Law
def test_tail_pool_zero_dilution_soft_corroboration_and_online_parity() -> None:
    """Task 2: zero dilution from routine channels, monotone soft corroboration, and <1e-6 online parity."""
    from zt_engine.engine.fusion import EXTENDED_MODEL_ORDER, TailRiskFusion
    from zt_engine.online import OnlineScorer
    from zt_engine.pipeline import TrustPipeline, online_consistency, prepare_cert

    rng = np.random.RandomState(7)
    n = 4000
    val_trust = rng.uniform(0.5, 1.0, size=(n, 6))
    val_conf = np.full((n, 6), 0.9, dtype=np.float64)
    benign = np.ones(n, dtype=bool)
    labels = np.zeros(n, dtype=bool)
    fusion = TailRiskFusion(
        names=EXTENDED_MODEL_ORDER,
        fixed_mode="tail_pool",
        weights={"m1_identity": 0.6, "m2_device": 1.0, "m3_behavior": 1.0, "m4_permission": 0.8, "m5_context": 1.0, "m6_joint": 1.25},
        tail_pool_tau0=0.10,
        tail_pool_q=2.0,
        tail_pool_eta_min=0.50,
    ).fit(val_trust, val_conf, benign, labels)

    # (a) Zero dilution: changing routine channels (trust=0.95 -> 0.99, both p_m >> tau0) leaves H_fused untouched
    #     beyond the tiny 1e-3 tie-breaker, unlike geometric mean noisy_or which dilutes with high-confidence channels.
    t_a = np.array([[0.95, 0.95, 0.95, 0.95, 0.95, 0.05]])
    c_low = np.array([[0.15, 0.15, 0.15, 0.15, 0.15, 0.80]])
    c_high = np.array([[1.00, 1.00, 1.00, 1.00, 1.00, 0.80]])
    s_low = float(fusion.fuse(t_a, c_low)[0])
    s_high = float(fusion.fuse(t_a, c_high)[0])
    assert abs(s_low - s_high) < 1e-12  # 100% zero dilution when routine channels have p_m >= tau_0!
    assert s_low < 0.05  # strong isolated m6_joint anomaly is NOT hard-killed

    # (b) Soft corroboration monotonicity: lowering a first-order channel trust strictly decreases fused trust.
    t_corrob = np.array([[0.95, 0.95, 0.51, 0.95, 0.95, 0.05]])
    s_corrob = float(fusion.fuse(t_corrob, c_high)[0])
    assert s_corrob < s_low

    # (c) End-to-end batch vs online parity under `tail_pool`.
    cfg = _small_config()
    prepared = prepare_cert(_synthetic_cert_stream(), cfg)
    pipe = TrustPipeline(cfg).fit(prepared)
    assert pipe.fusion.mode == "tail_pool"
    scored = pipe.score(prepared.ctx.reset_index(drop=True), reuse_ctx=True)
    ctx = prepared.ctx.reset_index(drop=True).sort_values("timestamp", kind="stable")
    scorer = OnlineScorer(pipe)
    online = {label: scorer.submit(row) for label, row in ctx.iterrows()}
    parity = online_consistency(online, scored)
    assert parity["max_abs_diff_fused"] < 1e-6 and parity["decision_mismatches"] == 0


# --------------------------------------------------------------------------- Task 3: Baselines
def test_causal_tabular_encoder_aligned_and_gids_lite_cold_start_fix() -> None:
    """Task 3.1 & 3.2: 4 missing columns aligned in CausalTabularEncoder; GIDS-Lite unseen users not inflated."""
    from zt_engine.eval.baselines import CausalTabularEncoder, RawTabularEncoder, run_gids_lite
    from zt_engine.pipeline import prepare_cert

    prepared = prepare_cert(_synthetic_cert_stream(), _small_config())
    enc = CausalTabularEncoder().fit(prepared.splits.train)
    raw_enc = RawTabularEncoder().fit(prepared.splits.train)
    x_aligned = enc.transform(prepared.ctx)
    x_raw = raw_enc.transform(prepared.ctx)
    assert x_aligned.shape[1] > x_raw.shape[1]
    assert np.isfinite(x_aligned).all() and np.isfinite(x_raw).all()

    # Verify each of the 4 newly added columns actually affects CausalTabularEncoder output.
    probe = prepared.ctx.iloc[:10].copy()
    base_x = enc.transform(probe)
    for col, val in (
        ("session_user_mismatch", True),
        ("host_user_cum_share", 0.99),
        ("ldap_absent_streak", 5),
        ("removable_exe_write", True),
    ):
        alt = probe.copy()
        alt[col] = val
        assert np.abs(enc.transform(alt) - base_x).max() > 0.0 or (probe[col] == val).all(), col

    # GIDS-Lite cold-start check: unseen users should not have extreme strawman score inflation over seen users.
    risk, _, _ = run_gids_lite(prepared, seed=42)
    test_df = prepared.splits.test
    test_idx = test_df.index.to_numpy()
    benign = ~test_df["eval_is_malicious_event"].to_numpy(dtype=bool)
    unseen = test_df["subject_id"].isin(prepared.splits.unseen_users).to_numpy()
    seen_med = float(np.median(risk[test_idx[benign & ~unseen]]))
    unseen_med = float(np.median(risk[test_idx[benign & unseen]]))
    assert np.isfinite(seen_med) and np.isfinite(unseen_med)
    assert unseen_med < seen_med + 3.0  # bounded role-scale surprise, not million-row N_tr blowup


def test_new_strong_baselines_and_counterfactual_gates() -> None:
    """Task 3.3-3.5: Raw-IF, Role-IF, Role-AE, and counterfactual auto-admitted gates run cleanly."""
    from zt_engine.eval.baselines import (
        CausalTabularEncoder,
        apply_counterfactual_gates,
        compute_auto_admitted_gates,
        evaluate_baseline_risk,
        run_raw_if,
        run_role_ae,
        run_role_if,
    )
    from zt_engine.pipeline import prepare_cert

    prepared = prepare_cert(_synthetic_cert_stream(), _small_config())
    x_all = CausalTabularEncoder().fit(prepared.splits.train).transform(prepared.ctx)
    gates = compute_auto_admitted_gates(prepared, max_benign_val_rate=5e-4)

    for name, fn in (
        ("raw_if", lambda: run_raw_if(prepared, seed=42, n_estimators=32, max_samples=256)),
        ("role_if", lambda: run_role_if(prepared, x_all, seed=42, n_estimators=32, max_samples=256, min_itadmin_rows=20)),
        ("role_ae", lambda: run_role_ae(prepared, x_all, device_name="cpu", seed=42, epochs=2, batch_size=64)),
    ):
        risk, fit_s, score_s = fn()
        assert len(risk) == len(prepared.ctx) and np.isfinite(risk).all(), name
        ev = evaluate_baseline_risk(name, risk, prepared, fit_seconds=fit_s, score_seconds=score_s)
        assert np.isfinite(ev["test"]["roc_auc"])
        cf_risk = apply_counterfactual_gates(risk, prepared, gates)
        assert len(cf_risk) == len(risk) and np.isfinite(cf_risk).all()
        # Any gated row must rank strictly above every ungated row.
        if gates["mask"].any() and (~gates["mask"]).any():
            assert cf_risk[gates["mask"]].min() > cf_risk[~gates["mask"]].max()


# --------------------------------------------------------------------------- Task 4: M3 Backbones, Shrinkage, Day-1, E2E Latency
@pytest.mark.parametrize("backbone", ["dual_gcn_gru", "plain_gru", "causal_transformer"])
def test_m3_pluggable_backbones_strict_causality_and_online_parity(backbone: str) -> None:
    """Task 4.1: all 3 M3 backbones are strictly causal (<1e-6) and match OnlineScorer bit-for-bit."""
    from tests.test_anti_leakage import _perturb_later_steps, _synthetic_context_frame
    from zt_engine.models.m3_behavior import BehaviorTrustModel, M3TrainData
    from zt_engine.online import OnlineScorer
    from zt_engine.pipeline import TrustPipeline, online_consistency, prepare_cert

    frame = _synthetic_context_frame(n_users=6, n_events=40, seed=5)
    model = BehaviorTrustModel(backbone=backbone, causal_only=True, window_size=12, hidden_dim=16, device="cpu")
    model.fit(M3TrainData(df=frame, loss_mask=np.ones(len(frame), dtype=bool)), epochs=1, batch_size=16, seed=5, steps_per_epoch=4)
    base = _synthetic_context_frame(n_users=1, n_events=24, seed=105)
    rng = np.random.RandomState(5)
    t = 10
    before = model.score_frame(base)
    after = model.score_frame(_perturb_later_steps(base, t, rng))
    assert np.max(np.abs(before.trust[: t + 1] - after.trust[: t + 1])) < 1e-6
    assert np.max(np.abs(before.extras["state_vec"][: t + 1] - after.extras["state_vec"][: t + 1])) < 1e-6

    # End-to-end online vs batch parity.
    cfg = _small_config()
    cfg["models"]["m3_behavior"]["backbone"] = backbone
    prepared = prepare_cert(_synthetic_cert_stream(n_users=8, n_events=60), cfg)
    pipe = TrustPipeline(cfg).fit(prepared)
    scored = pipe.score(prepared.ctx.reset_index(drop=True), reuse_ctx=True)
    ctx = prepared.ctx.reset_index(drop=True).sort_values("timestamp", kind="stable")
    scorer = OnlineScorer(pipe)
    online = {label: scorer.submit(row) for label, row in ctx.iterrows()}
    parity = online_consistency(online, scored)
    assert parity["max_abs_diff_m3_behavior"] < 1e-5, parity
    assert parity["max_abs_diff_fused"] < 1e-5, parity
    assert parity["decision_mismatches"] == 0, parity


def test_m3_disabled_and_shrinkage_three_modes(tmp_path: Path) -> None:
    """Task 4.1 & 4.2: `m3_behavior.enabled=False` runs end-to-end; shrinkage supports role_only/naive_user/z_shrink."""
    from tests.test_anti_leakage import _synthetic_context_frame
    from zt_engine.models.m3_behavior import BehaviorTrustModel, M3TrainData
    from zt_engine.online import OnlineScorer
    from zt_engine.pipeline import TrustPipeline, evaluate_cert, online_consistency, prepare_cert

    # 1) M3 disabled (`w/o M3`).
    cfg = _small_config()
    cfg["models"]["m3_behavior"]["enabled"] = False
    prepared = prepare_cert(_synthetic_cert_stream(n_users=8, n_events=60), cfg)
    pipe = TrustPipeline(cfg).fit(prepared)
    assert "m3_behavior" not in pipe.active_models and "m6_joint" in pipe.active_models
    res = evaluate_cert(pipe, prepared)
    assert res["m3_backbone"] == "disabled" and "rcad_ml_vs_full" in res
    ckpt = tmp_path / "wo_m3.pt"
    pipe.save(ckpt)
    loaded = TrustPipeline.load(ckpt).attach(prepared)
    scored = loaded.score(prepared.ctx.reset_index(drop=True), reuse_ctx=True)
    ctx = prepared.ctx.reset_index(drop=True).sort_values("timestamp", kind="stable")
    scorer = OnlineScorer(loaded)
    online = {label: scorer.submit(row) for label, row in ctx.iterrows()}
    parity = online_consistency(online, scored)
    assert parity["max_abs_diff_fused"] < 1e-6 and parity["decision_mismatches"] == 0

    # 2) Shrinkage 3 modes.
    frame = _synthetic_context_frame(n_users=6, n_events=70, seed=9)
    loss = np.ones(len(frame), dtype=bool)
    outputs = {}
    for mode in ("role_only", "naive_user", "z_shrink"):
        m3 = BehaviorTrustModel(
            window_size=10, hidden_dim=16, device="cpu", bayesian_shrinkage={"mode": mode, "min_user_events": 20}
        ).fit(M3TrainData(df=frame, loss_mask=loss), epochs=1, batch_size=16, seed=0, steps_per_epoch=4)
        outputs[mode] = m3.score_frame(frame).trust
        if mode == "role_only":
            assert m3.shrink is None
        else:
            assert m3.shrink is not None and len(m3.user_count) == 6
    assert np.abs(outputs["naive_user"] - outputs["role_only"]).max() > 1e-3
    assert np.abs(outputs["z_shrink"] - outputs["naive_user"]).max() > 1e-4


def test_day1_onboarding_cold_start_and_e2e_latency() -> None:
    """Task 4.3 & 4.4: True Day-1 Onboarding slice, RCAD-ML vs Full, and E2E single-thread CPU latency."""
    from zt_engine.pipeline import TrustPipeline, evaluate_cert, measure_latency, prepare_cert

    cfg = _small_config()
    prepared = prepare_cert(_synthetic_cert_stream(), cfg)
    pipe = TrustPipeline(cfg).fit(prepared)
    res = evaluate_cert(pipe, prepared)

    day1 = res["test_day1_onboarding_cold_start"]
    assert day1 is not None and "overall" in day1 and "first_7d" in day1 and "first_30d" in day1
    assert day1["overall"]["events"] == len(prepared.splits.unseen_users_test)
    assert "rcad_ml" in res["rcad_ml_vs_full"] and "rcad_full" in res["rcad_ml_vs_full"]

    lat = measure_latency(pipe, prepared, n_samples=20, subjects=4, include_context_update=True, single_thread=True)
    assert lat["torch_threads_measured"] == 1
    assert lat["e2e_context_update_mean_ms"] >= 0.0
    assert lat["e2e_single_request_mean_ms"] >= lat["single_request_mean_ms"]
    assert lat["consistency_online_vs_batch"]["decision_mismatches"] == 0


# --------------------------------------------------------------------------- Task 5: Paper Configs & A100 Suite
def test_paper_rcad_configs_strict_hyperparameter_parity() -> None:
    """Task 5.1: `paper_rcad_r52.yaml` and `paper_rcad_r62.yaml` share 100% identical algorithm hyperparameters."""
    r52 = yaml.safe_load((ROOT / "configs" / "paper_rcad_r52.yaml").read_text(encoding="utf-8"))
    r62 = yaml.safe_load((ROOT / "configs" / "paper_rcad_r62.yaml").read_text(encoding="utf-8"))
    algo_sections = ("models", "context", "fusion", "session_risk", "training", "policy", "hard_gates", "calibration", "zero_shot")
    for sec in algo_sections:
        assert r52[sec] == r62[sec], f"Mismatch in algorithm section {sec}"
    assert r52["context"]["use_canary_metadata"] is False
    assert r52["policy"]["own_host_readonly_step_up"] is False
    assert r52["session_risk"]["logoff_residual_carry"] is False
    assert r52["fusion"]["mode"] == "tail_pool"


def test_incremental_context_updater_end_to_end_parity_with_batch() -> None:
    """True E2E parity: stripping precomputed context cols and feeding IncrementalContextUpdater -> OnlineScorer
    must match batch `apply_train_fitted_context` -> `TrustPipeline.score` row-by-row (< 1e-6, 0 mismatches)."""
    from zt_engine.data.splits import CONTEXT_OUTPUT_COLUMNS
    from zt_engine.online import IncrementalContextUpdater, OnlineScorer
    from zt_engine.pipeline import TrustPipeline, online_consistency, prepare_cert

    cfg = _small_config()
    raw = _synthetic_cert_stream(n_users=10, n_events=65, seed=19)
    prepared = prepare_cert(raw, cfg)
    pipe = TrustPipeline(cfg).fit(prepared)

    ctx = prepared.ctx.reset_index(drop=True)
    batch_scored = pipe.score(ctx, reuse_ctx=False)

    # Drop all precomputed context columns before feeding raw events into IncrementalContextUpdater.
    raw_only = ctx.drop(columns=[c for c in CONTEXT_OUTPUT_COLUMNS if c != "cross_domain_flag"], errors="ignore").copy()
    raw_only["cross_domain_flag"] = False

    updater = IncrementalContextUpdater(
        owner_pc_map=prepared.artifacts.get("owner_pc_map"),
        host_domain_map=prepared.artifacts.get("host_domain_map"),
        tree_depth=prepared.artifacts.get("tree_depth"),
    )
    scorer = OnlineScorer(pipe)
    online_verdicts = {}
    for i, row in enumerate(raw_only.to_dict("records")):
        enriched = updater.update(row)
        # Verify critical streaming context columns match batch `splits.py` exactly on every row.
        for col in (
            "host_class",
            "is_sup_host",
            "session_user_mismatch",
            "recent_cross_host_count",
            "recent_usb_count_24h",
            "recent_usb_count_7d",
            "ldap_absent_streak",
            "cross_domain_flag",
        ):
            assert enriched[col] == ctx.loc[i, col], f"row {i} col {col}: {enriched[col]} != {ctx.loc[i, col]}"
        online_verdicts[i] = scorer.submit(enriched)

    parity = online_consistency(online_verdicts, batch_scored)
    assert parity["max_abs_diff_fused"] < 1e-6, parity
    assert parity["decision_mismatches"] == 0, parity


def test_a100_paper_suite_dry_run() -> None:
    """Task 5.2: `scripts/run_a100_paper_suite.py --stage all --dry-run` plans all 4 stages cleanly without duplicates."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_a100_paper_suite.py"), "--stage", "all", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    for marker in ("[Stage 1]", "[Stage 2]", "[Stage 3]", "[Stage 4]"):
        assert marker in proc.stdout
    # Stage 1 deduplicated to 8 unique variants (1 shared anchor + 7 ablations).
    stage1_runs = [ln for ln in proc.stdout.splitlines() if "stage1_r52_dev" in ln and "RUN:" in ln]
    assert len(stage1_runs) == 8, stage1_runs
    # Stage 4 adversarial covers both r52 and r62.
    assert "stage4_adversarial_r52" in proc.stdout and "stage4_adversarial_r62" in proc.stdout


def test_cert_r42_adapter_handles_no_activity_and_no_decoy_file(tmp_path: Path) -> None:
    """CERT r4.2 adapter: handles 6-col `file.csv` (no activity/to_removable_media) and absent `decoy_file.csv`."""
    from zt_engine.etl.cert_adapter import iter_cert_canonical_chunks

    (tmp_path / "LDAP").mkdir()
    (tmp_path / "answers" / "r4.2-1").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "employee_name": "Alice Smith",
                "user_id": "ALS0001",
                "email": "ALS0001@dtaa.com",
                "role": "ComputerProgrammer",
                "business_unit": "1",
                "functional_unit": "2 - ResearchAndEngineering",
                "department": "2 - SoftwareManagement",
                "team": "3 - Software",
                "supervisor": "",
            }
        ]
    ).to_csv(tmp_path / "LDAP" / "2010-01.csv", index=False)
    pd.DataFrame(
        [
            {
                "dataset": "4.2",
                "scenario": 1,
                "details": "r4.2-1-ALS0001.csv",
                "user": "ALS0001",
                "start": "01/02/2010 07:00:00",
                "end": "01/02/2010 08:00:00",
            }
        ]
    ).to_csv(tmp_path / "answers" / "insiders.csv", index=False)
    (tmp_path / "answers" / "r4.2-1" / "r4.2-1-ALS0001.csv").write_text(
        "file,{F1},01/02/2010 07:23:14,ALS0001,PC-0001,secret.doc,content\n", encoding="utf-8"
    )
    pd.DataFrame([{"id": "{L1}", "date": "01/02/2010 07:00:00", "user": "ALS0001", "pc": "PC-0001", "activity": "Logon"}]).to_csv(
        tmp_path / "logon.csv", index=False
    )
    pd.DataFrame([{"id": "{D1}", "date": "01/02/2010 07:21:00", "user": "ALS0001", "pc": "PC-0001", "activity": "Connect"}]).to_csv(
        tmp_path / "device.csv", index=False
    )
    # r4.2 file.csv: no `activity`, `to_removable_media`, or `from_removable_media` columns, and no `decoy_file.csv`.
    pd.DataFrame(
        [{"id": "{F1}", "date": "01/02/2010 07:23:14", "user": "ALS0001", "pc": "PC-0001", "filename": "secret.doc", "content": "hex words"}]
    ).to_csv(tmp_path / "file.csv", index=False)

    chunks = list(iter_cert_canonical_chunks(tmp_path, dataset_tag="4.2", use_canary_metadata=False))
    df = pd.concat(chunks, ignore_index=True)
    assert len(df) == 3
    frow = df[df["source_type"] == "file"].iloc[0]
    assert frow["action_canonical"] == "File_Write"
    assert bool(frow["exfil_channel_flag"]) is True
    assert str(frow["asset_id"]).startswith("removable|2 - ResearchAndEngineering|doc")
    from zt_engine.schema import AssetSensitivity

    assert int(frow["asset_sensitivity"]) == int(AssetSensitivity.C1_HIGH)  # C1_HIGH for R&D
    assert bool(frow["eval_is_malicious_event"]) is True
    assert bool(frow["eval_is_decoy_hit"]) is False
