"""Phase-2 P0 (V2.0 draft) step ablation on the local 300-user CERT subset.

Every (step, seed) pair gets its own config, output folder and checkpoint folder and runs in a
fresh process, so nothing leaks from one run into the next. `measure` re-opens a saved checkpoint
in a fresh process and times the single-request path on an otherwise idle CPU; `--src-dir` points
it at an archived source tree (Step 0 was fitted by the V1.5.1 code, so that code times it too).

Usage (project root):
    python scripts/run_phase2_p0_steps.py plan --steps 1,2,3,4 --seeds 42
    python scripts/run_phase2_p0_steps.py measure --steps 0,1,2,3,4,5a,5b --seeds 42
    python scripts/run_phase2_p0_steps.py collect

Steps (all 100% unsupervised: `purge_train_malicious=false`, `fusion.mode=noisy_or`, no val labels):
    0    V1.5.1 baseline, run and timed by the archived HEAD source tree (seed 42 = the sealed V1.5.1 run)
    1    M2 cold-start fix + M4 idle confidence + M5 (psi 16384, continuous tail, personal shift)
    1ns  step 1 with `RANK_SMOOTHING=0`: the sealed V1.5.1 tail law. Diagnostic only.
    2    step 1 + M3 Z-space Bayesian shrinkage
    3    step 2 + m6_joint, 128 axis-aligned trees (`use_random_proj: false`)
    4    step 2 + m6_joint, 96 axis-aligned + 4 x 8 oblique trees (`use_random_proj: true`)
    5a   step 3 + U2 logoff residual carry + SA-ZT inactive/off-hours/USB rule
    5b   step 4 + the same two
    v2   the sealed V2.0 configuration: the base config as it is (step 5a under the forward-window
         tail law and the hot-calibrated M5 tail)

Steps 1-5b were measured before the forward-window law and the M5 tail (2.0, 0.40) were adopted; rerunning
them today gives the current law, not the numbers of the Phase-2 P0 report. Only `v2` is the sealed law.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path("outputs/phase2_p0")
CKPT_ROOT = Path("checkpoints/phase2_p0")
BASELINE = "step0_v151"
HEAD_SRC = OUT_ROOT / "_head_src" / "src"
HEAD_CONFIG = OUT_ROOT / "_head_src" / "configs" / "mvp_local_cpu.yaml"
HEAD_SCRIPT = OUT_ROOT / "_head_src" / "scripts" / "train_and_eval_mvp.py"

# `m6`: None = off, False = axis-aligned trees only, True = the hybrid forest.
STEP_SWITCHES: dict[str, dict[str, bool | None]] = {
    "1": dict(shrinkage=False, m6=None, logoff_residual=False, inactive_usb=False),
    "1ns": dict(shrinkage=False, m6=None, logoff_residual=False, inactive_usb=False),
    "2": dict(shrinkage=True, m6=None, logoff_residual=False, inactive_usb=False),
    "3": dict(shrinkage=True, m6=False, logoff_residual=False, inactive_usb=False),
    "4": dict(shrinkage=True, m6=True, logoff_residual=False, inactive_usb=False),
    "5a": dict(shrinkage=True, m6=False, logoff_residual=True, inactive_usb=True),
    "5b": dict(shrinkage=True, m6=True, logoff_residual=True, inactive_usb=True),
    "v2": dict(shrinkage=True, m6=False, logoff_residual=True, inactive_usb=True),
}
RANK_SMOOTHING_OVERRIDE: dict[str, float] = {"1ns": 0.0}


def run_name(step: str, seed: int) -> str:
    if step == "0":
        return BASELINE if seed == 42 else f"{BASELINE}_seed{seed}"
    return f"step{step}_seed{seed}"


def locate(step: str, seed: int) -> tuple[str, Path, Path, Path]:
    """`(name, output dir, config, checkpoint)` of a run."""
    name = run_name(step, seed)
    if step == "0" and seed == 42:  # the sealed V1.5.1 run, fitted before this script existed
        return name, ROOT / OUT_ROOT / name, ROOT / OUT_ROOT / "step0_config.yaml", ROOT / CKPT_ROOT / "step0" / "trust_pipeline.pt"
    return name, ROOT / OUT_ROOT / name, ROOT / OUT_ROOT / name / "config.yaml", ROOT / CKPT_ROOT / name / "trust_pipeline.pt"


def build_config(base: dict[str, Any], step: str, seed: int) -> dict[str, Any]:
    switches = STEP_SWITCHES[step]
    cfg = copy.deepcopy(base)
    cfg["project"]["seed"] = int(seed)
    models = cfg.setdefault("models", {})
    models.setdefault("m3_behavior", {}).setdefault("bayesian_shrinkage", {})["enabled"] = switches["shrinkage"]
    m6 = models.setdefault("m6_joint", {})
    m6["enabled"] = switches["m6"] is not None
    if switches["m6"] is not None:
        m6["use_random_proj"] = switches["m6"]
    cfg.setdefault("session_risk", {})["logoff_residual_carry"] = switches["logoff_residual"]
    cfg.setdefault("policy", {})["inactive_offhours_usb_no_step_up"] = switches["inactive_usb"]
    cfg.setdefault("evaluation", {})["run_ablation_b"] = False
    name = run_name(step, seed)
    cfg["outputs"] = {"dir": f"{OUT_ROOT.as_posix()}/{name}", "checkpoints_dir": f"{CKPT_ROOT.as_posix()}/{name}"}
    return cfg


def child_env() -> dict[str, str]:
    return {**os.environ, "PYTHONIOENCODING": "utf-8"}


def parse_steps(text: str) -> list[str]:
    steps = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [s for s in steps if s != "0" and s not in STEP_SWITCHES]
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; choose from 0, {', '.join(STEP_SWITCHES)}")
    return steps


# ------------------------------------------------------------------ plan: fit + evaluate, one process per run


def run_baseline(seed: int, force: bool) -> None:
    """V1.5.1 at another seed: the archived source tree fits and evaluates it, with its own config and code."""
    name, out_dir, config_path, _ = locate("0", seed)
    if seed == 42:
        print(f"[plan] {name}: the sealed V1.5.1 run, nothing to do", flush=True)
        return
    if (out_dir / "mvp_metrics.json").exists() and not force:
        print(f"[plan] {name}: already done, skipping (--force to rerun)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / HEAD_CONFIG).read_text(encoding="utf-8"))
    cfg["project"]["seed"] = int(seed)
    cfg.setdefault("evaluation", {})["run_ablation_b"] = False
    cfg["outputs"] = {"dir": f"{OUT_ROOT.as_posix()}/{name}", "checkpoints_dir": f"{CKPT_ROOT.as_posix()}/{name}"}
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    command = [sys.executable, str(ROOT / HEAD_SCRIPT), "--config", str(config_path), "--base-dir", str(ROOT), "--skip-ablation-b"]
    print(f"[plan] {name}: running V1.5.1 from the archived source tree, log -> {out_dir / 'run.log'}", flush=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=child_env()).returncode
    print(f"[plan] {name}: exit code {code}, metrics {'written' if (out_dir / 'mvp_metrics.json').exists() else 'MISSING'}", flush=True)


def command_plan(args: argparse.Namespace) -> None:
    base = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    for step in parse_steps(args.steps):
        for seed in args.seeds:
            if step == "0":
                run_baseline(seed, args.force)
                continue
            name, out_dir, config_path, _ = locate(step, seed)
            out_dir.mkdir(parents=True, exist_ok=True)
            config_path.write_text(yaml.safe_dump(build_config(base, step, seed), sort_keys=False), encoding="utf-8")
            if (out_dir / "mvp_metrics.json").exists() and not args.force:
                print(f"[plan] {name}: already done, skipping (--force to rerun)", flush=True)
                continue
            command = [sys.executable, str(Path(__file__).resolve()), "_run", str(config_path)]
            if step in RANK_SMOOTHING_OVERRIDE:
                command += ["--rank-smoothing", str(RANK_SMOOTHING_OVERRIDE[step])]
            print(f"[plan] {name}: running, log -> {out_dir / 'run.log'}", flush=True)
            with (out_dir / "run.log").open("w", encoding="utf-8") as log:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=child_env()).returncode
            done = (out_dir / "mvp_metrics.json").exists()
            print(f"[plan] {name}: exit code {code}, metrics {'written' if done else 'MISSING'}", flush=True)


def command_run(config_path: Path, rank_smoothing: float | None) -> None:
    """Child process of `plan`: one fit + evaluation."""
    sys.path.insert(0, str(ROOT / "src"))
    from zt_engine.engine import fusion

    if rank_smoothing is not None:  # diagnostic only: 0.0 restores the sealed V1.5.1 interpolated rank
        fusion.RANK_SMOOTHING = float(rank_smoothing)
    from zt_engine.pipeline import load_config, run_mvp

    results = run_mvp(config_path, base_dir=ROOT, skip_ablation_b=True)
    test = results["test"]["malicious_event"]
    consistency = results["latency"]["consistency_online_vs_batch"]
    print(
        "[run] {} | ROC {:.4f} | PR {:.4f} | R@0.1% {:.4f} | R@1% {:.4f} | online mean {:.2f} ms | "
        "max online/batch diff {:.2e} | decision mismatches {}".format(
            config_path.parent.name,
            test["roc_auc"], test["pr_auc"], test["recall_at_fpr_0.001"], test["recall_at_fpr_0.01"],
            results["latency"]["single_request_mean_ms"],
            max(value for key, value in consistency.items() if key.startswith("max_abs_diff")),
            consistency["decision_mismatches"],
        ),
        flush=True,
    )


# ------------------------------------------------------------------ measure: idle-state online latency


def command_measure(args: argparse.Namespace) -> None:
    for step in parse_steps(args.steps):
        for seed in args.seeds:
            name, out_dir, config_path, ckpt_path = locate(step, seed)
            if not ckpt_path.exists():
                print(f"[measure] {name}: no checkpoint at {ckpt_path}, skipped", flush=True)
                continue
            grids = args.state_grid.split(",") if STEP_SWITCHES.get(step, {}).get("m6") is not None else ["keep"]
            for grid in grids:
                stem = "latency_idle" + (f"_{args.tag}" if args.tag else "") + ("" if grid == "keep" else f"_grid_{grid}")
                target = out_dir / f"{stem}.json"
                if target.exists() and not args.force:
                    print(f"[measure] {name} ({stem}): already measured, skipping", flush=True)
                    continue
                command = [
                    sys.executable, str(Path(__file__).resolve()), "_measure", str(config_path), str(ckpt_path),
                    "--subjects", str(args.subjects), "--samples", str(args.samples), "--grid", grid, "--out", str(target),
                ]
                if step == "0":
                    command += ["--src-dir", str(ROOT / HEAD_SRC)]
                print(f"[measure] {name} ({stem}): running", flush=True)
                with (out_dir / target.with_suffix(".log").name).open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=child_env(), check=False)


def command_measure_one(
    config_path: Path, ckpt_path: Path, out_path: Path, *, subjects: int, samples: int, grid: str, src_dir: Path | None
) -> None:
    """Child process of `measure`: load a checkpoint and time the single-request path."""
    sys.path.insert(0, str(src_dir or ROOT / "src"))
    from zt_engine.etl.build_parquet import load_canonical
    from zt_engine.pipeline import TrustPipeline, load_config, load_topology_source, measure_latency, prepare_cert

    config = load_config(config_path)
    proc = config["processed_data"]
    cert = load_canonical(ROOT / proc["cert_parquet"], ROOT / proc["vocab_maps_json"])
    topology = None  # same host-ownership scope as `run_mvp`
    if config.get("context", {}).get("owner_fit_scope", "full_train") == "full_train":
        full_parquet = proc.get("cert_full_parquet", proc["cert_parquet"])
        if Path(proc["cert_parquet"]).name != Path(full_parquet).name:
            topology = load_topology_source(ROOT / full_parquet)
    prepared = prepare_cert(cert, config, topology_source=topology)
    pipe = TrustPipeline.load(ckpt_path)
    pipe._ctx_frame = prepared.ctx
    pipe._ctx_scored = None
    applied = None
    joint = pipe.models.get("m6_joint")
    if joint is not None:
        if grid != "keep":  # parity probe: the same fitted forest scored with the state grid removed / restored
            joint.state_grid = 0.0 if grid == "off" else _default_grid()
        applied = float(joint.state_grid)
    result = measure_latency(pipe, prepared, subjects=subjects, n_samples=samples)
    result.update({"run": config_path.parent.name, "subjects": subjects, "samples_requested": samples, "state_grid": applied,
                   "code": "HEAD (V1.5.1 archive)" if src_dir else "working tree"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def _default_grid() -> float:
    from zt_engine.models.m6_joint import STATE_GRID

    return float(STATE_GRID)


# ------------------------------------------------------------------ collect: the comparison tables


def _max_diff(latency: dict[str, Any] | None) -> float | None:
    if not latency:
        return None
    return max(value for key, value in latency["consistency_online_vs_batch"].items() if key.startswith("max_abs_diff"))


def _probe(latency: dict[str, Any] | None, *keys: str) -> Any:
    """A value nested in an (optional) measurement: `latency[k1][k2]...`."""
    for key in keys:
        if latency is None:
            return None
        latency = latency.get(key)
    return latency


def summarize_run(
    name: str, metrics: dict[str, Any], latency: dict[str, Any] | None, wide: dict[str, Any] | None = None,
    grid_off: dict[str, Any] | None = None,
) -> dict[str, Any]:
    test, seen, unseen = metrics["test"], metrics["test_seen_users"], metrics["test_unseen_users_cold_start"]
    fb = metrics["test_false_block_rates"]
    spedia = metrics["zero_shot_cert_to_spedia"]
    adapted = spedia["transfer_settings"]["unsupervised_target_adapted"]
    latency = latency or metrics["latency"]
    consistency = latency["consistency_online_vs_batch"]
    modules = metrics["ablation_a_cert_test_modules"]
    joint = modules.get("m6_joint", {})
    return {
        "run": name,
        "roc_auc": test["malicious_event"]["roc_auc"],
        "pr_auc": test["malicious_event"]["pr_auc"],
        "recall_at_0.1pct": test["malicious_event"]["recall_at_fpr_0.001"],
        "recall_at_0.5pct": test["malicious_event"]["recall_at_fpr_0.005"],
        "recall_at_1pct": test["malicious_event"]["recall_at_fpr_0.01"],
        "recall_at_5pct": test["malicious_event"]["recall_at_fpr_0.05"],
        "op_point_recall": test["malicious_event"]["blocked_at_operating_point"]["recall"],
        "op_point_fpr": test["malicious_event"]["blocked_at_operating_point"]["fpr"],
        "seen_recall_at_1pct": seen["malicious_event"]["recall_at_fpr_0.01"],
        "unseen_recall_at_0.1pct": unseen["malicious_event"]["recall_at_fpr_0.001"],
        "unseen_recall_at_1pct": unseen["malicious_event"]["recall_at_fpr_0.01"],
        "unseen_benign_block_rate": unseen["benign_block_rate"],
        "itadmin_cross_host_logon_fb": fb["benign_itadmin_cross_host_logon"]["false_block_rate"],
        "itadmin_cross_host_all_fb": fb["benign_itadmin_all_cross_host_events"]["false_block_rate"],
        "decoy_hit_fb": fb["benign_decoy_file_hit"]["false_block_rate"],
        "employee_decoy_hit_fb": fb["benign_employee_decoy_file_hit"]["false_block_rate"],
        "benign_block_rate": fb["benign_overall"]["false_block_rate"],
        **{f"s{i}_recall": (metrics["per_scenario"].get(f"scenario_{i}") or {}).get("event_recall") for i in range(1, 6)},
        "btce_pre_exfil_rate": metrics["pre_exfiltration_lead_time"]["overall"]["pre_exfil_rate"],
        "state_grid": latency.get("state_grid"),
        "subjects": latency.get("subjects"),
        "in_run_mean_ms": metrics["latency"]["single_request_mean_ms"],
        "online_mean_ms": latency["single_request_mean_ms"],
        "online_cpu_mean_ms": latency.get("single_request_cpu_mean_ms"),
        "online_p50_ms": latency["single_request_p50_ms"],
        "online_p95_ms": latency["single_request_p95_ms"],
        "max_online_batch_diff": _max_diff(latency),
        "decision_mismatches": consistency["decision_mismatches"],
        "consistency_rows": consistency["rows"],
        "wide_mean_ms": _probe(wide, "single_request_mean_ms"),
        "wide_cpu_mean_ms": _probe(wide, "single_request_cpu_mean_ms"),
        "wide_p95_ms": _probe(wide, "single_request_p95_ms"),
        "wide_max_online_batch_diff": _max_diff(wide),
        "wide_decision_mismatches": _probe(wide, "consistency_online_vs_batch", "decision_mismatches"),
        "wide_rows": _probe(wide, "consistency_online_vs_batch", "rows"),
        "grid_off_max_diff_m6": _probe(grid_off, "consistency_online_vs_batch", "max_abs_diff_m6_joint"),
        "grid_off_max_diff_fused": _probe(grid_off, "consistency_online_vs_batch", "max_abs_diff_fused"),
        "grid_off_decision_mismatches": _probe(grid_off, "consistency_online_vs_batch", "decision_mismatches"),
        "spedia_roc_auc": spedia["protocol_a_high_confidence"]["roc_auc"],
        "spedia_pr_auc": spedia["protocol_a_high_confidence"]["pr_auc"],
        "spedia_recall_at_1pct": spedia["protocol_a_high_confidence"]["recall_at_fpr_0.01"],
        "spedia_adapted_roc_auc": adapted["full_m1_to_m5"]["labels"]["any_independent_label"]["roc_auc"],
        "spedia_adapted_sim_block_rate": adapted["full_m1_to_m5"]["operating_point"]["simulation_block_rate"],
        "spedia_unsup_budget_sim_flag_1pct": spedia["unsupervised_target_budget"]["by_budget"]["0.01"]["simulation_flag_rate"],
        "spedia_unsup_budget_recall_5pct": spedia["unsupervised_target_budget"]["by_budget"]["0.05"]["recall"]["high_conf_malicious"],
        "spedia_fixed_threshold_sim_block_rate": spedia["fixed_threshold_transfer"]["simulation_baseline_block_rate"],
        "spedia_without_m2_high_risk_cmd_r1": spedia["ablation_c_without_m2"]["without_m2"]["high_risk_command"]["recall_at_fpr_0.01"],
        "module_m3_pr_auc": modules["m3_behavior"]["pr_auc"],
        "module_m5_pr_auc": modules["m5_context"]["pr_auc"],
        "module_m6_roc_auc": joint.get("roc_auc"),
        "module_m6_pr_auc": joint.get("pr_auc"),
        "module_m6_recall_at_0.1pct": joint.get("recall_at_fpr_0.001"),
        "module_m6_recall_at_1pct": joint.get("recall_at_fpr_0.01"),
        "fusion_no_gate_pr_auc": modules["Fusion_noGate"]["pr_auc"],
        "fit_seconds": metrics.get("fit_seconds"),
        "total_runtime_seconds": metrics.get("total_runtime_seconds"),
        "peak_memory_mb": metrics.get("peak_memory_mb"),
        "m6_fit_log": metrics.get("m6_fit_log"),
    }


def _order(name: str) -> tuple[int, str, int]:
    step, _, seed = name.removeprefix("step").partition("_seed")
    return (0 if name == BASELINE else 1, step.split("_")[0], int(seed) if seed.isdigit() else 0)


def _pct(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{100.0 * value:.{digits}f}"


def _num(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|", *("| " + " | ".join(row) + " |" for row in rows)]


def _mean_std(values: list[float | None], *, share: bool = False) -> str:
    values = [value for value in values if value is not None]
    if not values:
        return "n/a"
    if len(values) == 1:
        return _num(100.0 * values[0]) if share else _num(values[0])
    if share:
        return f"{100.0 * statistics.mean(values):.2f} +/- {100.0 * statistics.stdev(values):.2f}"
    return f"{statistics.mean(values):.4f} +/- {statistics.stdev(values):.4f}"


def command_collect(args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    for out_dir in sorted((ROOT / OUT_ROOT).glob("step*")):
        if not out_dir.is_dir() or not (out_dir / "mvp_metrics.json").exists():
            continue
        metrics = json.loads((out_dir / "mvp_metrics.json").read_text(encoding="utf-8"))

        def load(suffix: str) -> dict[str, Any] | None:
            path = out_dir / f"latency_idle{suffix}.json"
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

        rows.append(summarize_run(out_dir.name, metrics, load(""), load("_wide"), load("_grid_off")))
    rows.sort(key=lambda row: _order(row["run"]))
    if not rows:
        raise SystemExit("no finished run under outputs/phase2_p0 yet")
    (ROOT / OUT_ROOT / "step_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    main = [row for row in rows if row["run"].endswith("_seed42") or row["run"] == BASELINE]
    base = next((row for row in rows if row["run"] == BASELINE), None)

    def delta(row: dict[str, Any], key: str) -> str:
        return "n/a" if base is None or row is base else f"{100.0 * (row[key] - base[key]):+.2f}"

    lines: list[str] = ["# Phase-2 P0 step comparison (CERT r5.2, 300 users, seed 42, 100% unsupervised)", ""]
    lines += _table(
        ["Step", "ROC-AUC", "PR-AUC", "dPR", "R@0.1%", "dR@0.1%", "R@0.5%", "R@1%", "dR@1%", "R@5%", "op recall", "op FPR"],
        [[row["run"], _num(row["roc_auc"]), _num(row["pr_auc"]), delta(row, "pr_auc"), _pct(row["recall_at_0.1pct"]), delta(row, "recall_at_0.1pct"),
          _pct(row["recall_at_0.5pct"]), _pct(row["recall_at_1pct"]), delta(row, "recall_at_1pct"), _pct(row["recall_at_5pct"]), _pct(row["op_point_recall"]),
          _pct(row["op_point_fpr"])]
         for row in main],
    )
    lines += ["", "## Cold start and false blocks", ""]
    lines += _table(
        ["Step", "Seen R@1%", "Unseen R@0.1%", "Unseen R@1%", "Unseen benign block", "ITAdmin logon FB", "ITAdmin cross-host FB", "decoy FB",
         "employee decoy FB", "benign block", "BTCE pre-exfil"],
        [[row["run"], _pct(row["seen_recall_at_1pct"]), _pct(row["unseen_recall_at_0.1pct"]), _pct(row["unseen_recall_at_1pct"]),
          _pct(row["unseen_benign_block_rate"]), _pct(row["itadmin_cross_host_logon_fb"]), _pct(row["itadmin_cross_host_all_fb"]), _pct(row["decoy_hit_fb"]),
          _pct(row["employee_decoy_hit_fb"]), _pct(row["benign_block_rate"]), _pct(row["btce_pre_exfil_rate"])] for row in main],
    )
    lines += ["", "## Scenario recall", ""]
    present = [i for i in range(1, 6) if any(row[f"s{i}_recall"] is not None for row in main)]
    lines += _table(["Step", *(f"S{i}" for i in present)], [[row["run"], *(_pct(row[f"s{i}_recall"]) for i in present)] for row in main])
    lines += ["", "## Single modules on the test split (standalone, no gates)", ""]
    lines += _table(
        ["Step", "M3 PR-AUC", "M5 PR-AUC", "M6 ROC-AUC", "M6 PR-AUC", "M6 R@0.1%", "M6 R@1%", "Fusion PR-AUC (no gate)"],
        [[row["run"], _num(row["module_m3_pr_auc"]), _num(row["module_m5_pr_auc"]), _num(row["module_m6_roc_auc"]), _num(row["module_m6_pr_auc"]),
          _pct(row["module_m6_recall_at_0.1pct"]), _pct(row["module_m6_recall_at_1pct"]), _num(row["fusion_no_gate_pr_auc"])] for row in main],
    )
    lines += ["", "## Online single-request latency (fresh process; default protocol = 24 subjects / 192 timed test events; wide = 2,000)", ""]
    lines += _table(
        ["Step", "in-run mean ms", "mean ms", "CPU mean ms", "p50 ms", "p95 ms", "wide mean ms", "wide CPU mean ms", "wide p95 ms"],
        [[row["run"], _num(row["in_run_mean_ms"], 2), _num(row["online_mean_ms"], 2), _num(row["online_cpu_mean_ms"], 2), _num(row["online_p50_ms"], 2),
          _num(row["online_p95_ms"], 2), _num(row["wide_mean_ms"], 2), _num(row["wide_cpu_mean_ms"], 2), _num(row["wide_p95_ms"], 2)] for row in main],
    )
    lines += ["", "## Online vs batch (max abs difference over every channel and the fused trust; decision mismatches)", ""]
    lines += _table(
        ["Step", "default: max diff", "mismatches / rows", "wide: max diff", "mismatches / rows", "state grid off: max diff M6 / fused", "mismatches", "state grid"],
        [[row["run"], f"{row['max_online_batch_diff']:.2e}", f"{row['decision_mismatches']} / {row['consistency_rows']}",
          _num(row["wide_max_online_batch_diff"], 2) if row["wide_max_online_batch_diff"] is None else f"{row['wide_max_online_batch_diff']:.2e}",
          "n/a" if row["wide_rows"] is None else f"{row['wide_decision_mismatches']} / {row['wide_rows']}",
          "n/a" if row["grid_off_max_diff_m6"] is None else f"{row['grid_off_max_diff_m6']:.2e} / {row['grid_off_max_diff_fused']:.2e}",
          "n/a" if row["grid_off_decision_mismatches"] is None else str(row["grid_off_decision_mismatches"]),
          "n/a" if row.get("state_grid") is None else str(row["state_grid"])] for row in main],
    )
    lines += ["", "## SPEDIA compatibility (zero-shot, no target labels)", ""]
    lines += _table(
        ["Step", "A ROC-AUC", "A PR-AUC", "A R@1%", "adapted ROC", "adapted sim block", "unsup 1% sim flag", "unsup 5% recall",
         "CERT threshold sim block", "w/o M2 high-risk cmd R@1%"],
        [[row["run"], _num(row["spedia_roc_auc"]), _num(row["spedia_pr_auc"]), _pct(row["spedia_recall_at_1pct"]), _num(row["spedia_adapted_roc_auc"]),
          _pct(row["spedia_adapted_sim_block_rate"], 2), _pct(row["spedia_unsup_budget_sim_flag_1pct"]), _pct(row["spedia_unsup_budget_recall_5pct"]),
          _pct(row["spedia_fixed_threshold_sim_block_rate"]), _pct(row["spedia_without_m2_high_risk_cmd_r1"])] for row in main],
    )
    seeds = sorted({int(row["run"].rsplit("_seed", 1)[1]) for row in rows if "_seed" in row["run"]})
    groups = [("0 (V1.5.1)", [row for row in rows if row["run"] == BASELINE or row["run"].startswith(f"{BASELINE}_seed")])]
    groups += [(step, [row for row in rows if row["run"].startswith(f"step{step}_seed")]) for step in STEP_SWITCHES]
    multi = [(step, group) for step, group in groups if len(group) > 1]
    if multi:
        keys = ("roc_auc", "pr_auc", "recall_at_0.1pct", "recall_at_0.5pct", "recall_at_1pct", "seen_recall_at_1pct", "unseen_recall_at_1pct",
                "unseen_benign_block_rate", "itadmin_cross_host_logon_fb", "itadmin_cross_host_all_fb", "decoy_hit_fb", "employee_decoy_hit_fb",
                "s1_recall", "s2_recall", "s3_recall", "s4_recall", "btce_pre_exfil_rate", "module_m5_pr_auc")
        heads = ["ROC-AUC", "PR-AUC", "R@0.1%", "R@0.5%", "R@1%", "Seen R@1%", "Unseen R@1%", "Unseen block", "ITAdmin logon FB", "ITAdmin cross-host FB",
                 "decoy FB", "employee decoy FB", "S1", "S2", "S3", "S4", "BTCE", "M5 PR-AUC"]
        aucs = {"roc_auc", "pr_auc", "module_m5_pr_auc"}  # every other column is a share printed in percent

        def cell(row: dict[str, Any], key: str) -> str:
            return _num(row[key]) if key in aucs else _pct(row[key])

        lines += ["", f"## Seed robustness (seeds {', '.join(map(str, seeds))}; mean +/- sample std)", ""]
        seed_rows = []
        for step, group in multi:
            seed_rows.append([f"step {step} (n={len(group)})"] + [_mean_std([row[key] for row in group], share=key not in aucs) for key in keys])
            for row in group:
                seed_rows.append([f"    {row['run']}"] + [cell(row, key) for key in keys])
        lines += _table(["Step", *heads], seed_rows)
    lines += ["", "## Cost", ""]
    lines += _table(
        ["Step", "fit s", "total s", "peak MB", "M6 fit (Non-Admin bucket)"],
        [[row["run"], _num(row["fit_seconds"], 0), _num(row["total_runtime_seconds"], 0), _num(row["peak_memory_mb"], 0),
          "n/a" if not row["m6_fit_log"] else json.dumps(row["m6_fit_log"].get("Non-Admin", row["m6_fit_log"]), ensure_ascii=False)] for row in main],
    )
    (ROOT / OUT_ROOT / "step_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="Fit + evaluate the requested (step, seed) runs, one process each.")
    plan.add_argument("--steps", default="1,2,3,4", help="Comma-separated step labels (see module docstring).")
    plan.add_argument("--seeds", type=int, nargs="+", default=[42])
    plan.add_argument("--base-config", default=str(ROOT / "configs" / "mvp_local_cpu.yaml"))
    plan.add_argument("--force", action="store_true", help="Rerun even when the metrics file already exists.")

    measure = commands.add_parser("measure", help="Time the single-request path of saved checkpoints on an idle CPU.")
    measure.add_argument("--steps", default="0,1,2,3,4")
    measure.add_argument("--seeds", type=int, nargs="+", default=[42])
    measure.add_argument("--subjects", type=int, default=24)
    measure.add_argument("--samples", type=int, default=200)
    measure.add_argument("--state-grid", default="keep", help="`keep`, or a comma-separated list of `off` / `on` for joint-channel steps.")
    measure.add_argument("--tag", default="", help="Suffix of the result file, e.g. `wide` for a larger consistency sample.")
    measure.add_argument("--force", action="store_true")

    commands.add_parser("collect", help="Write outputs/phase2_p0/step_comparison.{json,md} from every finished run.")

    run = commands.add_parser("_run")
    run.add_argument("config", type=Path)
    run.add_argument("--rank-smoothing", type=float, default=None)

    one = commands.add_parser("_measure")
    one.add_argument("config", type=Path)
    one.add_argument("checkpoint", type=Path)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--subjects", type=int, default=24)
    one.add_argument("--samples", type=int, default=200)
    one.add_argument("--grid", default="keep")
    one.add_argument("--src-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "plan":
        command_plan(args)
    elif args.command == "_run":
        command_run(args.config, args.rank_smoothing)
    elif args.command == "measure":
        command_measure(args)
    elif args.command == "_measure":
        command_measure_one(
            args.config, args.checkpoint, args.out, subjects=args.subjects, samples=args.samples, grid=args.grid, src_dir=args.src_dir
        )
    else:
        command_collect(args)


if __name__ == "__main__":
    main()
