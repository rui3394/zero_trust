"""CLI runner for same-protocol top-venue baseline comparison on CERT r5.2 (Paper Table 1).

Runs IsolationForest, GIDS-Lite (CCS'26), DeepLog (CCS'17 / LAN Table II), ISFL-AE (TIFS'26),
and LAN-Unsup (TIFS'24 causal) on the *exact* same train/val/test temporal splits, 200 unseen
cold-start users, zero-cheat-word causal context, and val-calibrated 1% FPR threshold as T01.

Saves `baseline_comparison.json` and `baseline_comparison.md` incrementally after each baseline
so Google Drive never loses completed results if a Colab runtime disconnects.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.etl.build_parquet import load_canonical  # noqa: E402
from zt_engine.eval.baselines import (  # noqa: E402
    ALL_BASELINES,
    COUNTERFACTUAL_GATE_TARGETS,
    CausalTabularEncoder,
    apply_counterfactual_gates,
    compute_auto_admitted_gates,
    evaluate_baseline_risk,
    extract_t01_rows_from_mvp,
    render_baseline_comparison_md,
    run_deeplog,
    run_gids_lite,
    run_isfl_ae,
    run_isolation_forest,
    run_lan_unsup,
    run_raw_if,
    run_role_ae,
    run_role_if,
)
from zt_engine.eval.metrics import peak_memory_mb, to_jsonable  # noqa: E402
from zt_engine.eval.statistics import test_score_frame, write_test_scores  # noqa: E402
from zt_engine.pipeline import load_config, load_topology_source, prepare_cert  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run same-protocol CERT r5.2 baseline comparisons.")
    parser.add_argument("--config", type=Path, default=Path("configs/mvp_local_cpu.yaml"))
    parser.add_argument("--base-dir", type=Path, default=ROOT)
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=list(ALL_BASELINES),
        default=list(ALL_BASELINES),
        help="Subset of baselines to run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep already-completed baselines in baseline_comparison.json and only run missing ones.",
    )
    parser.add_argument(
        "--mvp-metrics",
        type=Path,
        default=None,
        help="Optional path to T01 mvp_metrics.json (defaults to <outputs.dir>/mvp_metrics.json).",
    )
    parser.add_argument(
        "--no-counterfactual-gates",
        action="store_true",
        help="Skip overlaying identical auto-admitted val-budget hard gates onto IF/Role-IF/ISFL-AE/Role-AE.",
    )
    return parser.parse_args()


def _persist(
    out_dir: Path,
    results: dict[str, Any],
    meta: dict[str, Any],
    mvp_path: Path,
) -> None:
    merged = dict(results)
    if mvp_path.exists():
        mvp = json.loads(mvp_path.read_text(encoding="utf-8"))
        merged.update(extract_t01_rows_from_mvp(mvp))
    payload = {"meta": meta, "baselines": merged}
    (out_dir / "baseline_comparison.json").write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = render_baseline_comparison_md(merged, meta=meta)
    (out_dir / "baseline_comparison.md").write_text(md, encoding="utf-8")


def main() -> None:
    args = parse_args()
    base = args.base_dir
    started = time.perf_counter()
    cfg_path = base / args.config if not args.config.is_absolute() else args.config
    config = load_config(cfg_path)
    seed = int(config["project"].get("seed", 42))
    device_name = str(config["project"].get("device", "auto"))
    target_val_fpr = float(config.get("calibration", {}).get("target_val_fpr", 0.01))
    m3_cfg = config.get("models", {}).get("m3_behavior", {})
    # A config may leave these empty (the engine then trains by `steps_per_epoch`): the sequence baselines
    # budget by samples, so they take the same defaults as their own signatures.
    seq_epochs = int(m3_cfg.get("epochs") or 10)
    seq_samples = int(m3_cfg.get("samples_per_epoch") or 38_400)

    proc, out_cfg = config["processed_data"], config["outputs"]
    out_dir = base / out_cfg["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    mvp_path = args.mvp_metrics or (out_dir / "mvp_metrics.json")
    json_path = out_dir / "baseline_comparison.json"

    valid_keys = set(ALL_BASELINES) | {f"{b}_plus_gates" for b in COUNTERFACTUAL_GATE_TARGETS}
    results: dict[str, Any] = {}
    if args.resume and json_path.exists():
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        for k, v in prev.get("baselines", {}).items():
            if k in valid_keys:
                results[k] = v
        print(f"[baselines] Resuming with already-completed baselines: {list(results.keys())}", flush=True)

    print(f"[baselines] Loading CERT ({proc['cert_parquet']}) ...", flush=True)
    vocab_path = base / proc["vocab_maps_json"]
    cert = load_canonical(base / proc["cert_parquet"], vocab_path)
    topology = None
    if config.get("context", {}).get("owner_fit_scope", "full_train") == "full_train":
        full_parquet = proc.get("cert_full_parquet", proc["cert_parquet"])
        if Path(proc["cert_parquet"]).name != Path(full_parquet).name:
            topology = load_topology_source(base / full_parquet)
    prepared = prepare_cert(cert, config, topology_source=topology)
    del cert, topology
    gc.collect()

    test_df = prepared.splits.test
    meta = {
        "config": str(args.config),
        "dataset_tag": str(config.get("raw_data", {}).get("cert_dataset_tag", "5.2")),
        "split": {k: list(v) for k, v in config.get("split", {}).items() if k in ("train", "val", "test")},
        "device": "cuda" if (device_name == "auto" and torch.cuda.is_available()) else device_name,
        "seed": seed,
        "total_events": int(len(prepared.ctx)),
        "train_events": int(len(prepared.splits.train)),
        "val_events": int(len(prepared.splits.val)),
        "test_events": int(len(test_df)),
        "test_positives": int(test_df["eval_is_malicious_event"].sum()),
        "unseen_users": int(len(prepared.splits.unseen_users)),
        "target_val_fpr": target_val_fpr,
    }
    print(
        f"[baselines] Prepared {meta['total_events']:,} events "
        f"(train={meta['train_events']:,}, val={meta['val_events']:,}, test={meta['test_events']:,}, "
        f"pos={meta['test_positives']:,}, unseen_users={meta['unseen_users']})",
        flush=True,
    )

    # Fit shared tabular matrix only if any tabular/AE baseline needs to run.
    tabular_baselines = ("isolation_forest", "role_if", "isfl_ae", "role_ae")
    need_tabular = any(b in args.baselines and b not in results for b in tabular_baselines)
    x_all = None
    if need_tabular:
        t_enc = time.perf_counter()
        enc = CausalTabularEncoder().fit(prepared.splits.train)
        x_all = enc.transform(prepared.ctx)
        print(f"[baselines] Built aligned causal tabular matrix {x_all.shape} in {time.perf_counter()-t_enc:.1f}s", flush=True)

    # Precompute identical auto-admitted validation-budget hard gates for counterfactual comparisons.
    do_cf_gates = not args.no_counterfactual_gates
    gate_bundle = None
    if do_cf_gates and any(
        b in args.baselines and (b not in results or f"{b}_plus_gates" not in results)
        for b in COUNTERFACTUAL_GATE_TARGETS
    ):
        max_gate_rate = float(config.get("hard_gates", {}).get("max_benign_val_rate", 5e-4))
        t_gate = time.perf_counter()
        gate_bundle = compute_auto_admitted_gates(prepared, max_benign_val_rate=max_gate_rate)
        meta["counterfactual_enabled_gates"] = list(gate_bundle["enabled_gates"])
        print(
            f"[baselines] Auto-admitted counterfactual gates ({len(gate_bundle['enabled_gates'])}): "
            f"{gate_bundle['enabled_gates']} in {time.perf_counter()-t_gate:.1f}s",
            flush=True,
        )

    is_small = len(prepared.splits.train) < 300_000
    s1_ep = 6 if is_small else 10
    s2_ep = 5 if is_small else 8

    for name in args.baselines:
        need_base = name not in results
        need_cf = do_cf_gates and (name in COUNTERFACTUAL_GATE_TARGETS) and (f"{name}_plus_gates" not in results)
        if not need_base and not need_cf:
            print(f"[baselines] Skipping {name} (already completed).", flush=True)
            continue
        print(f"\n[baselines] === Running {name} ===", flush=True)
        if name == "raw_if":
            risk, fit_s, score_s = run_raw_if(prepared, seed=seed)
        elif name == "isolation_forest":
            assert x_all is not None
            risk, fit_s, score_s = run_isolation_forest(prepared, x_all, seed=seed)
        elif name == "role_if":
            assert x_all is not None
            risk, fit_s, score_s = run_role_if(prepared, x_all, seed=seed)
        elif name == "gids_lite":
            risk, fit_s, score_s = run_gids_lite(prepared, seed=seed)
        elif name == "isfl_ae":
            assert x_all is not None
            risk, fit_s, score_s = run_isfl_ae(
                prepared, x_all, device_name=device_name, seed=seed, stage1_epochs=s1_ep, stage2_epochs=s2_ep
            )
        elif name == "role_ae":
            assert x_all is not None
            risk, fit_s, score_s = run_role_ae(
                prepared, x_all, device_name=device_name, seed=seed, epochs=s1_ep
            )
        elif name == "deeplog":
            risk, fit_s, score_s = run_deeplog(
                prepared,
                device_name=device_name,
                seed=seed,
                epochs=min(seq_epochs, 10),
                samples_per_epoch=seq_samples,
            )
        elif name == "lan_unsup":
            risk, fit_s, score_s = run_lan_unsup(
                prepared,
                device_name=device_name,
                seed=seed,
                epochs=min(seq_epochs, 10),
                samples_per_epoch=seq_samples,
            )
        else:
            raise ValueError(f"Unknown baseline: {name}")

        if need_base:
            entry = evaluate_baseline_risk(
                name, risk, prepared, fit_seconds=fit_s, score_seconds=score_s, target_val_fpr=target_val_fpr
            )
            results[name] = entry
            write_test_scores(
                out_dir / f"test_scores_{name}.parquet", test_score_frame(test_df, {"score": risk[test_df.index.to_numpy()]})
            )
            t = entry["test"]
            op = t["blocked_at_operating_point"]
            un = entry["test_unseen_users_cold_start"]
            print(
                f"[baselines] DONE {name} | fit={fit_s:.1f}s score={score_s:.1f}s | "
                f"Test AUC={t['roc_auc']:.4f} PR={t['pr_auc']:.4f} "
                f"R@0.1%={100*t['recall_at_fpr_0.001']:.2f}% R@1%={100*t['recall_at_fpr_0.01']:.2f}% "
                f"@op={100*op['recall']:.2f}%/{100*op['fpr']:.2f}% | "
                f"Unseen AUC={un['roc_auc']:.4f}",
                flush=True,
            )

        if need_cf and gate_bundle is not None:
            cf_name = f"{name}_plus_gates"
            cf_risk = apply_counterfactual_gates(risk, prepared, gate_bundle)
            cf_entry = evaluate_baseline_risk(
                cf_name, cf_risk, prepared, fit_seconds=fit_s, score_seconds=score_s, target_val_fpr=target_val_fpr
            )
            cf_entry["enabled_gates"] = list(gate_bundle["enabled_gates"])
            results[cf_name] = cf_entry
            write_test_scores(
                out_dir / f"test_scores_{cf_name}.parquet",
                test_score_frame(test_df, {"score": cf_risk[test_df.index.to_numpy()]}),
            )
            ct = cf_entry["test"]
            cop = ct["blocked_at_operating_point"]
            print(
                f"[baselines] DONE {cf_name} | Test AUC={ct['roc_auc']:.4f} PR={ct['pr_auc']:.4f} "
                f"R@0.1%={100*ct['recall_at_fpr_0.001']:.2f}% R@1%={100*ct['recall_at_fpr_0.01']:.2f}% "
                f"@op={100*cop['recall']:.2f}%/{100*cop['fpr']:.2f}%",
                flush=True,
            )
            del cf_risk

        # Release tabular matrix once all tabular/AE baselines have finished to keep peak RAM low.
        if x_all is not None and all(
            (b in results and (not do_cf_gates or b not in COUNTERFACTUAL_GATE_TARGETS or f"{b}_plus_gates" in results))
            or b not in args.baselines
            for b in tabular_baselines
        ):
            del x_all
            x_all = None
        del risk
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        meta["peak_memory_mb"] = peak_memory_mb()
        meta["elapsed_seconds"] = time.perf_counter() - started
        _persist(out_dir, results, meta, mvp_path)

    # Final persist even if all baselines were resumed.
    meta["peak_memory_mb"] = peak_memory_mb()
    meta["elapsed_seconds"] = time.perf_counter() - started
    _persist(out_dir, results, meta, mvp_path)
    print(f"\n[baselines] All done in {meta['elapsed_seconds']:.1f}s | peak_mem={meta['peak_memory_mb']:.0f} MB", flush=True)
    print((out_dir / "baseline_comparison.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
