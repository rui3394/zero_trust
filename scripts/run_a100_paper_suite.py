"""A100 Paper Experiment Master Suite (4-stage resumable orchestrator for CCF-A submission).

Usage:
    python scripts/run_a100_paper_suite.py --stage 1            # r5.2 Val/Dev backbone, shrinkage, canary, fusion
    python scripts/run_a100_paper_suite.py --stage 2            # r5.2 + r6.2 main + 8 baselines + CF gates + LOO + Day-1
    python scripts/run_a100_paper_suite.py --stage 3            # 5 seeds + 10,000-resample paired bootstrap & DeLong
    python scripts/run_a100_paper_suite.py --stage 4            # 1%-10% poisoning + EG6 evasion + single-thread CPU E2E audit
    python scripts/run_a100_paper_suite.py --stage all          # run stages 1..4 sequentially with resume
    python scripts/run_a100_paper_suite.py --stage all --dry-run
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PAPER_CONFIGS = {
    "r42": "configs/paper_rcad_r42.yaml",
    "r52": "configs/paper_rcad_r52.yaml",
    "r62": "configs/paper_rcad_r62.yaml",
}
DEFAULT_SEEDS = "42,2025,3407,7,1234"


def _run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, log_path: Path | None = None, dry_run: bool = False) -> None:
    cmd_str = " ".join(str(c) for c in cmd)
    print(f"[a100-suite] RUN: {cmd_str}", flush=True)
    if dry_run:
        return
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=merged_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            rc = proc.wait()
    else:
        rc = subprocess.run(cmd, cwd=ROOT, env=merged_env, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"Command failed (exit={rc}): {cmd_str}")


def _write_variant_config(base_cfg: dict[str, Any], out_dir: Path, ckpt_dir: Path, mutator: Any) -> Path:
    cfg = copy.deepcopy(base_cfg)
    mutator(cfg)
    cfg["outputs"]["dir"] = out_dir.as_posix()
    cfg["outputs"]["checkpoints_dir"] = ckpt_dir.as_posix()
    cfg_path = out_dir / "config.yaml"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return cfg_path


def _extract_headline(metrics: dict[str, Any]) -> dict[str, Any]:
    val_m = metrics.get("val", {}).get("malicious_event", {})
    test_m = metrics.get("test", {}).get("malicious_event", {})
    ml_m = metrics.get("rcad_ml_vs_full", {}).get("rcad_ml", {}).get("test", {})
    ab = metrics.get("ablation_a_cert_test_modules", {})
    return {
        "val_roc_auc": val_m.get("roc_auc"),
        "val_pr_auc": val_m.get("pr_auc"),
        "val_r01": val_m.get("recall_at_fpr_0.001"),
        "val_r1": val_m.get("recall_at_fpr_0.01"),
        "test_roc_auc": test_m.get("roc_auc"),
        "test_pr_auc": test_m.get("pr_auc"),
        "test_r01": test_m.get("recall_at_fpr_0.001"),
        "test_r1": test_m.get("recall_at_fpr_0.01"),
        "rcad_ml_pr_auc": ml_m.get("pr_auc"),
        "rcad_ml_r1": ml_m.get("recall_at_fpr_0.01"),
        "fusion_nogate_pr_auc": ab.get("Fusion_noGate", {}).get("pr_auc"),
        "m6_joint_pr_auc": ab.get("m6_joint", {}).get("pr_auc"),
        "fit_seconds": metrics.get("fit_seconds"),
    }


# ---------------------------------------------------------------------------
# Stage 1: r5.2 Dev/Val Backbone, Shrinkage, Canary & Fusion Selection
# ---------------------------------------------------------------------------
def run_stage_1(base_dir: Path, out_root: Path, *, dry_run: bool = False) -> None:
    print("\n" + "=" * 72 + "\n[Stage 1] r5.2 Backbone / Shrinkage / Canary / Fusion Selection\n" + "=" * 72, flush=True)
    base_cfg = yaml.safe_load((base_dir / PAPER_CONFIGS["r52"]).read_text(encoding="utf-8"))
    stage_dir = out_root / "stage1_r52_dev"
    ckpt_root = base_dir / "checkpoints" / out_root.name / "stage1_r52_dev"

    # Deduplicated Stage-1 matrix: `rcad_anchor` is the canonical paper_rcad_r52 config
    # (dual_gcn_gru + z_shrink + canary_off + tail_pool), shared across all 4 ablation axes so it trains once.
    variants: list[tuple[str, Any]] = [
        ("rcad_anchor", lambda c: None),
        ("backbone_wo_m3", lambda c: c["models"]["m3_behavior"].update({"enabled": False})),
        ("backbone_plain_gru", lambda c: c["models"]["m3_behavior"].update({"enabled": True, "backbone": "plain_gru"})),
        ("backbone_causal_transformer", lambda c: c["models"]["m3_behavior"].update({"enabled": True, "backbone": "causal_transformer"})),
        ("shrinkage_role_only", lambda c: c["models"]["m3_behavior"]["bayesian_shrinkage"].update({"mode": "role_only", "enabled": False})),
        ("shrinkage_naive_user", lambda c: c["models"]["m3_behavior"]["bayesian_shrinkage"].update({"mode": "naive_user", "enabled": True})),
        ("canary_on", lambda c: c["context"].update({"use_canary_metadata": True})),
        ("fusion_noisy_or", lambda c: c["fusion"].update({"mode": "noisy_or"})),
    ]

    summary: dict[str, Any] = {}
    for tag, mutator in variants:
        v_dir = stage_dir / tag
        metrics_path = v_dir / "mvp_metrics.json"
        cfg_path = _write_variant_config(base_cfg, v_dir, ckpt_root / tag, mutator)
        if metrics_path.exists():
            print(f"[Stage 1] Resume skip {tag} ({metrics_path} exists)", flush=True)
        else:
            _run_cmd(
                [sys.executable, "-u", str(ROOT / "scripts" / "train_and_eval_mvp.py"), "--config", str(cfg_path), "--base-dir", str(base_dir), "--skip-ablation-b"],
                log_path=v_dir / "run.log",
                dry_run=dry_run,
            )
        if not dry_run and metrics_path.exists():
            summary[tag] = _extract_headline(json.loads(metrics_path.read_text(encoding="utf-8")))

    if not dry_run and summary:
        (stage_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        lines = [
            "# Stage 1: r5.2 Backbone, Shrinkage, Canary & Fusion Selection",
            "",
            "| Variant | Val AUC | Val PR | Val R@0.1% | Val R@1% | Test AUC | Test PR | Test R@0.1% | Test R@1% | Fusion_noGate PR | m6_joint PR |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for tag, r in summary.items():
            f4 = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
            fp = lambda v: "n/a" if v is None else f"{100 * v:.2f}%"  # noqa: E731
            lines.append(
                f"| {tag} | {f4(r['val_roc_auc'])} | {f4(r['val_pr_auc'])} | {fp(r['val_r01'])} | {fp(r['val_r1'])} | "
                f"{f4(r['test_roc_auc'])} | {f4(r['test_pr_auc'])} | {fp(r['test_r01'])} | {fp(r['test_r1'])} | "
                f"{f4(r['fusion_nogate_pr_auc'])} | {f4(r['m6_joint_pr_auc'])} |"
            )
        (stage_dir / "stage1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Stage 2: Main Experiments (r5.2 + r6.2) + 8 Baselines + CF Gates + LOO + Day-1
# ---------------------------------------------------------------------------
def _run_loo_ablation(dataset: str, cfg_path: Path, base_dir: Path, out_dir: Path, *, dry_run: bool = False) -> None:
    loo_json = out_dir / f"loo_ablation_{dataset}.json"
    if loo_json.exists():
        print(f"[Stage 2] Resume skip LOO ablation for {dataset} ({loo_json} exists)", flush=True)
        return
    if dry_run:
        print(f"[Stage 2] DRY-RUN: Leave-One-Out ablation for {dataset} -> {loo_json}", flush=True)
        return

    from zt_engine.eval.metrics import compute_low_fpr_metrics, to_jsonable
    from zt_engine.pipeline import TrustPipeline, ckpt_dir_check, load_cert_stream, load_config, prepare_cert

    config = load_config(cfg_path)
    vocab_path = base_dir / config["processed_data"]["vocab_maps_json"]
    cert, topo = load_cert_stream(config, base_dir, vocab_path)
    prepared = prepare_cert(cert, config, topology_source=topo)
    del cert, topo
    gc.collect()

    ckpt_path = ckpt_dir_check(base_dir, config)
    pipe = TrustPipeline.load(ckpt_path).attach(prepared)
    scored_full = pipe._score_context()
    test_idx = prepared.splits.test.index.to_numpy()
    val_idx = prepared.splits.val.index.to_numpy()
    y_test = prepared.splits.test["eval_is_malicious_event"].to_numpy(dtype=bool)

    from zt_engine.models.base import labeled_benign_mask

    val_ben = labeled_benign_mask(prepared.splits.val)

    def _eval_subset(drop_channels: tuple[str, ...], *, use_session: bool = True, use_gates: bool = True) -> dict[str, Any]:
        keep = [m for m in pipe.active_models if m not in drop_channels]
        sub_fusion = pipe.fusion.without(*drop_channels) if drop_channels else pipe.fusion
        trust_cols = tuple(f"trust_{m.split('_')[0]}" for m in keep)
        conf_cols = tuple(f"conf_{m.split('_')[0]}" for m in keep)
        t_all = pipe._model_matrix(scored_full, trust_cols)
        c_all = pipe._model_matrix(scored_full, conf_cols)
        ungated = sub_fusion.fuse(t_all, c_all)
        gate_mask = scored_full["hard_gated"].to_numpy(dtype=bool) if use_gates else np.zeros(len(scored_full), dtype=bool)
        if use_session and pipe.session_risk.enabled:
            from zt_engine.engine.session_risk import SessionRiskAccumulator

            sess = SessionRiskAccumulator(
                enabled=True,
                half_life_sec=pipe.session_risk.half_life_sec,
                carry_weight=pipe.session_risk.carry_weight,
                reset_gap_sec=pipe.session_risk.reset_gap_sec,
                mild_fpr=pipe.session_risk.mild_fpr,
                logoff_residual=pipe.session_risk.logoff_residual,
            ).fit((1.0 - ungated[val_idx])[val_ben])
            eff = sess.apply_frame(scored_full, ungated, gate_mask)
        else:
            eff = ungated
        if use_gates:
            from zt_engine.engine.gates import gate_rank_tier

            tier = gate_rank_tier(scored_full["gate_reason"].to_numpy(), pipe.gate_val_rates)
            risk_test = tier[test_idx] + (1.0 - eff[test_idx])
        else:
            risk_test = 1.0 - eff[test_idx]
        return compute_low_fpr_metrics(y_test, risk_test)

    loo: dict[str, Any] = {
        "Full (RCAD-Full)": _eval_subset(()),
        "w/o HardGates (RCAD-ML)": _eval_subset((), use_gates=False),
        "w/o SessionRisk": _eval_subset((), use_session=False),
    }
    for ch in pipe.active_models:
        loo[f"w/o {ch}"] = _eval_subset((ch,))

    loo_json.write_text(json.dumps(to_jsonable(loo), indent=2), encoding="utf-8")
    lines = [
        f"# Leave-One-Out Ablation — CERT {dataset}",
        "",
        "| Variant | ROC-AUC | PR-AUC | R@0.1% | R@0.5% | R@1% | R@5% |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in loo.items():
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
            f"{100 * m['recall_at_fpr_0.001']:.2f}% | {100 * m['recall_at_fpr_0.005']:.2f}% | "
            f"{100 * m['recall_at_fpr_0.01']:.2f}% | {100 * m['recall_at_fpr_0.05']:.2f}% |"
        )
    (out_dir / f"loo_ablation_{dataset}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Stage 2] LOO ablation written -> {loo_json}", flush=True)


def run_stage_2(base_dir: Path, datasets: list[str], *, dry_run: bool = False) -> None:
    print("\n" + "=" * 72 + "\n[Stage 2] Main RCAD Runs + 8 Baselines + Counterfactual Gates + LOO\n" + "=" * 72, flush=True)
    for ds in datasets:
        cfg_path = base_dir / PAPER_CONFIGS[ds]
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        out_dir = base_dir / cfg["outputs"]["dir"]
        if (out_dir / "mvp_metrics.json").exists():
            print(f"[Stage 2] Resume skip main RCAD {ds} ({out_dir / 'mvp_metrics.json'} exists)", flush=True)
        else:
            _run_cmd(
                [sys.executable, "-u", str(ROOT / "scripts" / "train_and_eval_mvp.py"), "--config", str(cfg_path), "--base-dir", str(base_dir)],
                log_path=out_dir / "train_eval.log",
                dry_run=dry_run,
            )
        _run_cmd(
            [sys.executable, "-u", str(ROOT / "scripts" / "run_baselines_cert.py"), "--config", str(cfg_path), "--base-dir", str(base_dir), "--resume"],
            log_path=out_dir / "baselines.log",
            dry_run=dry_run,
        )
        _run_loo_ablation(ds, cfg_path, base_dir, out_dir, dry_run=dry_run)


# ---------------------------------------------------------------------------
# Stage 3: 5 Seeds + 10,000-Resample Paired Bootstrap & DeLong Tests
# ---------------------------------------------------------------------------
def run_stage_3(base_dir: Path, datasets: list[str], seeds: str, resamples: int, *, dry_run: bool = False) -> None:
    print("\n" + "=" * 72 + "\n[Stage 3] 5-Seed Variance + 10,000-Resample Paired Bootstrap\n" + "=" * 72, flush=True)
    for ds in datasets:
        cfg_path = base_dir / PAPER_CONFIGS[ds]
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        main_out = base_dir / cfg["outputs"]["dir"]
        seeds_root = base_dir / "outputs" / f"paper_rcad_seeds_{ds}"
        _run_cmd(
            [sys.executable, "-u", str(ROOT / "scripts" / "run_seeds_cert.py"), "plan", "--config", str(cfg_path), "--root", str(seeds_root), "--seeds", seeds],
            dry_run=dry_run,
        )
        run_cmd = [
            sys.executable, "-u", str(ROOT / "scripts" / "run_seeds_cert.py"), "run",
            "--config", str(cfg_path), "--root", str(seeds_root), "--seeds", seeds, "--skip-ablation-b",
        ]
        if (main_out / "mvp_metrics.json").exists():
            run_cmd += ["--reuse", f"42={main_out}"]
        _run_cmd(run_cmd, dry_run=dry_run)
        _run_cmd(
            [sys.executable, "-u", str(ROOT / "scripts" / "run_seeds_cert.py"), "collect", "--root", str(seeds_root)],
            dry_run=dry_run,
        )
        sig_cmd = [
            sys.executable, "-u", str(ROOT / "scripts" / "significance_cert.py"),
            "--run", str(main_out), "--resamples", str(resamples),
        ]
        if ds == "r62":
            sig_cmd += ["--exclude-scenario", "2"]
        _run_cmd(sig_cmd, log_path=main_out / "significance.log", dry_run=dry_run)


# ---------------------------------------------------------------------------
# Stage 4: Poisoning Curve + EG6 Evasion + Single-Thread CPU E2E & 50k Consistency
# ---------------------------------------------------------------------------
def run_cpu_audit_worker(cfg_path: Path, base_dir: Path, out_json: Path, *, latency_samples: int = 1000, consistency_rows: int = 50_000) -> None:
    """Single-thread CPU E2E latency + wide-sample batch/online consistency audit on a full checkpoint."""
    import torch

    from zt_engine.eval.metrics import to_jsonable
    from zt_engine.online import IncrementalContextUpdater, OnlineScorer
    from zt_engine.pipeline import TrustPipeline, ckpt_dir_check, load_cert_stream, load_config, measure_latency, online_consistency, prepare_cert

    torch.set_num_threads(1)
    config = load_config(cfg_path)
    vocab_path = base_dir / config["processed_data"]["vocab_maps_json"]
    cert, topo = load_cert_stream(config, base_dir, vocab_path)
    prepared = prepare_cert(cert, config, topology_source=topo)
    del cert, topo
    gc.collect()

    ckpt_path = ckpt_dir_check(base_dir, config)
    pipe = TrustPipeline.load(ckpt_path)
    if "m3_behavior" in pipe.models and pipe.models["m3_behavior"].net is not None:
        pipe.models["m3_behavior"].net = pipe.models["m3_behavior"].net.to("cpu")
        pipe.models["m3_behavior"].device = torch.device("cpu")
    pipe.attach(prepared)

    # 1) Single-thread CPU wide-sample E2E latency.
    lat = measure_latency(
        pipe,
        prepared,
        n_samples=latency_samples,
        subjects=50,
        include_context_update=True,
        single_thread=True,
    )

    # 2) Wide-sample chronological batch-vs-online parity check (up to `consistency_rows` consecutive events).
    ctx = prepared.ctx
    n_check = min(len(ctx), consistency_rows)
    sub_ctx = ctx.iloc[:n_check].reset_index(drop=True)
    batch_scored = pipe.score(sub_ctx, reuse_ctx=False)
    scorer = OnlineScorer(pipe)
    updater = IncrementalContextUpdater(
        owner_pc_map=prepared.artifacts.get("owner_pc_map"),
        host_domain_map=prepared.artifacts.get("host_domain_map"),
        tree_depth=prepared.artifacts.get("tree_depth"),
    )
    t0 = time.perf_counter()
    online_verdicts = {}
    for i, row in enumerate(sub_ctx.to_dict("records")):
        enriched = updater.update(row)
        online_verdicts[i] = scorer.submit(enriched)
    elapsed_s = time.perf_counter() - t0
    parity = online_consistency(online_verdicts, batch_scored)

    report = {
        "config": str(cfg_path),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch_num_threads": int(torch.get_num_threads()),
        "device": "cpu",
        "e2e_latency": lat,
        "wide_consistency": {
            **parity,
            "checked_rows": int(n_check),
            "total_seconds": float(elapsed_s),
            "mean_e2e_ms_over_stream": float(1000.0 * elapsed_s / max(n_check, 1)),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
    print(f"[Stage 4 CPU Audit] Done -> {out_json} | parity={parity}", flush=True)


def run_stage_4(base_dir: Path, out_root: Path, datasets: list[str], *, latency_samples: int, consistency_rows: int, dry_run: bool = False) -> None:
    print("\n" + "=" * 72 + "\n[Stage 4] Poisoning + EG6 Evasion + Single-Thread CPU E2E Audit\n" + "=" * 72, flush=True)
    for ds in datasets:
        adv_root = out_root / f"stage4_adversarial_{ds}"
        cfg_ds = base_dir / PAPER_CONFIGS[ds]
        _run_cmd(
            [
                sys.executable, "-u", str(ROOT / "scripts" / "run_adversarial_cert.py"), "run",
                "--config", str(cfg_ds), "--root", str(adv_root), "--set", "main", "--resume",
            ],
            log_path=adv_root / "adversarial.log",
            dry_run=dry_run,
        )
        _run_cmd(
            [sys.executable, "-u", str(ROOT / "scripts" / "run_adversarial_cert.py"), "collect", "--root", str(adv_root)],
            dry_run=dry_run,
        )

    cpu_env = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    for ds in datasets:
        cfg_path = base_dir / PAPER_CONFIGS[ds]
        audit_json = out_root / "stage4_cpu_audit" / f"cpu_e2e_audit_{ds}.json"
        if audit_json.exists():
            print(f"[Stage 4] Resume skip CPU E2E audit for {ds} ({audit_json} exists)", flush=True)
            continue
        _run_cmd(
            [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--cpu-audit-worker", str(cfg_path),
                "--cpu-audit-out", str(audit_json),
                "--base-dir", str(base_dir),
                "--latency-samples", str(latency_samples),
                "--consistency-rows", str(consistency_rows),
            ],
            env=cpu_env,
            log_path=audit_json.with_suffix(".log"),
            dry_run=dry_run,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RCAD A100 4-Stage Paper Experiment Suite.")
    parser.add_argument("--stage", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--base-dir", type=Path, default=ROOT)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/paper_a100_suite"))
    parser.add_argument("--datasets", type=str, default="r52,r62")
    parser.add_argument("--seeds", type=str, default=DEFAULT_SEEDS)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--latency-samples", type=int, default=1000)
    parser.add_argument("--consistency-rows", type=int, default=50_000)
    parser.add_argument("--dry-run", action="store_true")
    # Internal worker hook for single-thread CPU E2E audit.
    parser.add_argument("--cpu-audit-worker", type=Path, default=None)
    parser.add_argument("--cpu-audit-out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = args.base_dir if args.base_dir.is_absolute() else (ROOT / args.base_dir)
    if args.cpu_audit_worker is not None:
        assert args.cpu_audit_out is not None
        run_cpu_audit_worker(
            args.cpu_audit_worker,
            base_dir,
            args.cpu_audit_out,
            latency_samples=args.latency_samples,
            consistency_rows=args.consistency_rows,
        )
        return

    out_root = args.out_root if args.out_root.is_absolute() else (base_dir / args.out_root)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    stages = ["1", "2", "3", "4"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "1":
            run_stage_1(base_dir, out_root, dry_run=args.dry_run)
        elif st == "2":
            run_stage_2(base_dir, datasets, dry_run=args.dry_run)
        elif st == "3":
            run_stage_3(base_dir, datasets, args.seeds, args.resamples, dry_run=args.dry_run)
        elif st == "4":
            run_stage_4(
                base_dir,
                out_root,
                datasets,
                latency_samples=args.latency_samples,
                consistency_rows=args.consistency_rows,
                dry_run=args.dry_run,
            )


if __name__ == "__main__":
    main()
