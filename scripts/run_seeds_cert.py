"""Multi-seed driver: one isolated run per seed, resumable, with per-seed insider bookkeeping.

    python scripts/run_seeds_cert.py plan    --config configs/colab_t4_full.yaml --root outputs/seeds_r52_v20 --seeds 42,2025,3407
    python scripts/run_seeds_cert.py run     --config ... --root outputs/seeds_r52_v20 --seeds 42,2025,3407 --skip-ablation-b
    python scripts/run_seeds_cert.py collect --root outputs/seeds_r52_v20

Each seed gets `<root>/seed<N>/config.yaml` (the base config with only `project.seed`,
`outputs.dir` and `outputs.checkpoints_dir` changed) and runs in a fresh process, so the memory of
the previous seed is returned to the OS. A seed whose `mvp_metrics.json` already exists is not run
again (resume); `--reuse <seed>=<sealed output dir>` records a sealed run for that seed instead of
running it again. With `--baselines` the paired baselines (IsolationForest, ISFL-AE, ...) are run on
each seed's own holdout - also on resume, whenever the seed has no `baseline_comparison.json` yet.
`collect` writes the mean +/- sample std of every headline metric for T01 and for each paired
baseline, and records, per seed, which insiders fell into the cold-start holdout: with four
observable insiders (r6.2) that is sampling variance and must not be read as model variance.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

# The six pre-registered primary metrics first (review ruling 2), the secondary ones after them.
HEADLINE: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("pr_auc", ("test", "malicious_event", "pr_auc")),
    ("recall_at_fpr_0.001", ("test", "malicious_event", "recall_at_fpr_0.001")),
    ("recall_at_fpr_0.01", ("test", "malicious_event", "recall_at_fpr_0.01")),
    ("unseen_benign_block_rate", ("test_unseen_users_cold_start", "benign_block_rate")),
    ("itadmin_cross_host_logon_fb", ("test_false_block_rates", "benign_itadmin_cross_host_logon", "false_block_rate")),
    ("btce_pre_exfil_rate", ("pre_exfiltration_lead_time", "overall", "pre_exfil_rate")),
    ("roc_auc", ("test", "malicious_event", "roc_auc")),
    ("recall_at_fpr_0.005", ("test", "malicious_event", "recall_at_fpr_0.005")),
    ("recall_at_fpr_0.05", ("test", "malicious_event", "recall_at_fpr_0.05")),
    ("operating_point_recall", ("test", "malicious_event", "blocked_at_operating_point", "recall")),
    ("operating_point_fpr", ("test", "malicious_event", "blocked_at_operating_point", "fpr")),
    ("seen_roc_auc", ("test_seen_users", "malicious_event", "roc_auc")),
    ("seen_pr_auc", ("test_seen_users", "malicious_event", "pr_auc")),
    ("seen_recall_at_fpr_0.01", ("test_seen_users", "malicious_event", "recall_at_fpr_0.01")),
    ("unseen_roc_auc", ("test_unseen_users_cold_start", "malicious_event", "roc_auc")),
    ("unseen_recall_at_fpr_0.01", ("test_unseen_users_cold_start", "malicious_event", "recall_at_fpr_0.01")),
    ("employee_decoy_fb", ("test_false_block_rates", "benign_employee_decoy_file_hit", "false_block_rate")),
    ("btce_median_lead_hours", ("pre_exfiltration_lead_time", "overall", "median_lead_time_before_end_hours")),
)
PRIMARY = HEADLINE[:6]
SHARES = frozenset({  # reported in percent
    "recall_at_fpr_0.001", "recall_at_fpr_0.005", "recall_at_fpr_0.01", "recall_at_fpr_0.05", "operating_point_recall",
    "operating_point_fpr", "seen_recall_at_fpr_0.01", "unseen_recall_at_fpr_0.01", "unseen_benign_block_rate",
    "itadmin_cross_host_logon_fb", "employee_decoy_fb", "btce_pre_exfil_rate",
})


def _get(results: dict[str, Any], path: tuple[Any, ...]) -> Any:
    for key in path:
        if results is None:
            return None
        results = results.get(key) if isinstance(results, dict) else None
    return results


def _seeds(text: str) -> list[int]:
    seeds = sorted({int(part) for part in text.split(",") if part.strip()})
    if not seeds:
        raise SystemExit("no seed given")
    return seeds


def _seed_dir(root: Path, seed: int) -> Path:
    return root / f"seed{seed}"


def _seed_config(base: dict[str, Any], base_dir: Path, root: Path, seed: int) -> dict[str, Any]:
    """The base config with the seed and its private output / checkpoint directories (paths relative to `base_dir`)."""
    config = copy.deepcopy(base)
    config["project"]["seed"] = int(seed)
    try:
        relative_root = root.relative_to(base_dir).as_posix()
    except ValueError:  # the root lies outside the project: absolute paths
        relative_root = root.as_posix()
    config["outputs"]["dir"] = f"{relative_root}/seed{seed}"
    config["outputs"]["checkpoints_dir"] = f"checkpoints/{root.name}/seed{seed}"
    return config


def _resolve(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """(config, root, base_dir) as absolute paths; relative ones hang off the project root."""
    base_dir = args.base_dir if args.base_dir.is_absolute() else ROOT / args.base_dir
    config = args.config if args.config.is_absolute() else base_dir / args.config
    root = args.root if args.root.is_absolute() else base_dir / args.root
    return config, root, base_dir


def command_plan(args: argparse.Namespace) -> int:
    config_path, root, base_dir = _resolve(args)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for seed in _seeds(args.seeds):
        seed_dir = _seed_dir(root, seed)
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "config.yaml").write_text(
            yaml.safe_dump(_seed_config(base, base_dir, root, seed), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        print(f"[seeds] seed {seed}: {seed_dir / 'config.yaml'} -> outputs {root / f'seed{seed}'}")
    return 0


def _parse_reuse(items: list[str]) -> dict[int, Path]:
    reuse: dict[int, Path] = {}
    for item in items:
        seed, _, sealed = item.partition("=")
        if not sealed:
            raise SystemExit(f"--reuse expects <seed>=<sealed output dir>, got {item!r}")
        reuse[int(seed)] = Path(sealed)
    return reuse


def _stream(command: list[str], log_path: Path) -> int:
    """Run a project script, mirror its output into a log and return its exit code."""
    print(f"[seeds] {' '.join(command)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def _run_baselines(seed_dir: Path, config_path: Path, base_dir: Path, baselines: list[str]) -> bool:
    """The paired baselines of one seed (its own holdout), resuming whatever is already complete."""
    command = [
        sys.executable, "-u", str(ROOT / "scripts" / "run_baselines_cert.py"),
        "--config", str(config_path), "--base-dir", str(base_dir), "--resume", "--baselines", *baselines,
    ]
    ok = _stream(command, seed_dir / "baselines.log") == 0 and (seed_dir / "baseline_comparison.json").exists()
    if not ok:
        print(f"[seeds] {seed_dir.name}: baselines FAILED (re-run the same command to retry)", flush=True)
    return ok


def command_run(args: argparse.Namespace) -> int:
    _, root, base_dir = _resolve(args)
    reuse = _parse_reuse(args.reuse)
    wanted = [part.strip() for part in args.baselines.split(",") if part.strip()]
    failed: list[int] = []
    for seed in _seeds(args.seeds):
        seed_dir = _seed_dir(root, seed)
        config_path = seed_dir / "config.yaml"
        if seed in reuse:
            if not (reuse[seed] / "mvp_metrics.json").exists():
                raise SystemExit(f"--reuse {seed}: {reuse[seed] / 'mvp_metrics.json'} does not exist")
            seed_dir.mkdir(parents=True, exist_ok=True)
            # The run comes with everything the tables need: its metrics, its per-event scores and, when it
            # has them, its paired baselines.
            brought = ["mvp_metrics.json", "baseline_comparison.json", *(path.name for path in sorted(reuse[seed].glob("test_scores_*.parquet")))]
            for name in dict.fromkeys(brought):
                if (reuse[seed] / name).exists():
                    shutil.copy2(reuse[seed] / name, seed_dir / name)
            (seed_dir / "REUSED_FROM.txt").write_text(f"{reuse[seed]}\n", encoding="utf-8")
            print(f"[seeds] seed {seed}: recorded the run {reuse[seed]} (not re-run)", flush=True)
        elif (seed_dir / "mvp_metrics.json").exists():
            print(f"[seeds] seed {seed}: run already complete ({seed_dir / 'mvp_metrics.json'}), skipping", flush=True)
        else:
            if not config_path.exists():
                raise SystemExit(f"{config_path} is missing: run `plan` first")
            command = [
                sys.executable, "-u", str(ROOT / "scripts" / "train_and_eval_mvp.py"),
                "--config", str(config_path), "--base-dir", str(base_dir),
            ]
            if args.skip_ablation_b:
                command.append("--skip-ablation-b")
            if _stream(command, seed_dir / "run.log") or not (seed_dir / "mvp_metrics.json").exists():
                failed.append(seed)
                print(f"[seeds] seed {seed} FAILED", flush=True)
                continue
            print(f"[seeds] seed {seed} done", flush=True)
        # The same seed's holdout, so the baselines are paired with this run. A run that is complete
        # without them (an interrupted earlier resume, a reused sealed run) gets them now.
        if wanted and not (seed_dir / "baseline_comparison.json").exists():
            if not config_path.exists():
                raise SystemExit(f"{config_path} is missing: run `plan` first")
            if not _run_baselines(seed_dir, config_path, base_dir, wanted):
                failed.append(seed)
    if failed:
        print(f"[seeds] failed seeds: {failed} (re-run the same command to retry only these)", flush=True)
        return 1
    return 0


def _fmt(name: str, values: list[float | None]) -> str:
    finite = [v for v in values if v is not None]
    if not finite:
        return "n/a"
    mean, std = statistics.mean(finite), statistics.stdev(finite) if len(finite) > 1 else 0.0
    scale, digits = (100.0, 2) if name in SHARES else (1.0, 4)
    return f"{scale * mean:.{digits}f} +/- {scale * std:.{digits}f}"


def command_collect(args: argparse.Namespace) -> int:
    root = args.root if args.root.is_absolute() else ROOT / args.root
    rows: dict[int, dict[str, Any]] = {}
    for seed_dir in sorted(root.glob("seed*")):
        metrics_path = seed_dir / "mvp_metrics.json"
        if not seed_dir.is_dir() or not metrics_path.exists():
            continue
        results = json.loads(metrics_path.read_text(encoding="utf-8"))
        row: dict[str, Any] = {name: _get(results, path) for name, path in HEADLINE}
        lead = results["pre_exfiltration_lead_time"]["overall"]
        row.update(
            btce_detected=f"{lead['insiders_detected']}/{lead['insiders_in_test']}",
            test_events=results["test"]["events"],
            test_positives=results["test"]["malicious_event"].get("positives"),
            val_positives=results["splits"].get("val_positives"),
            test_insiders=results["splits"].get("test_insiders"),
            per_scenario={key: value.get("event_recall") for key, value in results["per_scenario"].items()},
            peak_memory_mb=results.get("peak_memory_mb"),
            reused_from=(seed_dir / "REUSED_FROM.txt").read_text(encoding="utf-8").strip() if (seed_dir / "REUSED_FROM.txt").exists() else None,
        )
        rows[int(seed_dir.name.removeprefix("seed"))] = row
        # The seed's paired baselines (same holdout, same seeds): the same metrics, read from `baseline_comparison.json`.
        row["baselines"], row["baseline_scenarios"] = _baseline_rows(seed_dir)
    if not rows:
        raise SystemExit(f"no completed seed under {args.root}")
    seeds = sorted(rows)
    numeric = [name for name, _ in HEADLINE]
    summary = {name: {str(seed): rows[seed][name] for seed in seeds} for name in numeric}
    table: list[str] = [
        f"# Seed statistics ({args.root.name}, seeds {', '.join(map(str, seeds))}; mean +/- sample std over seeds)",
        "",
        "The six pre-registered primary metrics come first, the secondary ones after them.",
        "",
        "| Metric | " + " | ".join(f"seed {seed}" for seed in seeds) + " | mean +/- std |",
        "| --- | " + " | ".join("---" for _ in seeds) + " | --- |",
    ]

    def cell(name: str, value: Any) -> str:
        if value is None:
            return "n/a"
        scale, digits = (100.0, 2) if name in SHARES else (1.0, 4)
        return f"{scale * value:.{digits}f}"

    for name in numeric:
        table.append(f"| {name} | " + " | ".join(cell(name, rows[seed][name]) for seed in seeds) + f" | {_fmt(name, [rows[seed][name] for seed in seeds])} |")
    table += ["", "| Run fact | " + " | ".join(f"seed {seed}" for seed in seeds) + " |", "| --- | " + " | ".join("---" for _ in seeds) + " |"]
    for key in ("btce_detected", "test_events", "test_positives", "val_positives", "peak_memory_mb"):
        table.append(f"| {key} | " + " | ".join(str(rows[seed].get(key)) for seed in seeds) + " |")
    table += ["", "## Insiders in the test split by cold-start status (per seed)", "",
              "| Seed | seen | unseen (cold-start holdout) | scenario event recall |", "| --- | --- | --- | --- |"]
    for seed in seeds:
        insiders = rows[seed].get("test_insiders") or {}
        scenarios = ", ".join(f"S{k.split('_')[1]}: {cell('operating_point_recall', v) if v is not None else 'n/a'}" for k, v in (rows[seed]["per_scenario"] or {}).items())
        table.append(f"| {seed} | {', '.join(insiders.get('seen', []))} | {', '.join(insiders.get('unseen', []))} | {scenarios} |")
    reused = {seed: rows[seed]["reused_from"] for seed in seeds if rows[seed].get("reused_from")}
    if reused:
        table += ["", "Reused sealed runs (not re-run): " + ", ".join(f"seed {seed} <- {path}" for seed, path in reused.items()) + "."]
    paired = _paired_rows(rows, seeds)
    if paired["baselines"]:
        have = {name: [seed for seed in seeds if name in rows[seed]["baselines"]] for name in paired["baselines"]}
        table += [
            "", "## Paired baselines (re-run on each seed's own holdout; mean +/- sample std over the seeds that have them)", "",
            "| Baseline | Metric | " + " | ".join(f"seed {seed}" for seed in seeds) + " | mean +/- std |",
            "| --- | --- | " + " | ".join("---" for _ in seeds) + " | --- |",
        ]
        for name in paired["baselines"]:
            for metric in numeric:
                values = [rows[seed]["baselines"].get(name, {}).get(metric) for seed in seeds]
                table.append(f"| {name} | {metric} | " + " | ".join(cell(metric, v) for v in values) + f" | {_fmt(metric, values)} |")
        table += ["", "| Baseline | Scenario | " + " | ".join(f"seed {seed}" for seed in seeds) + " | mean +/- std |",
                  "| --- | --- | " + " | ".join("---" for _ in seeds) + " | --- |"]
        for name in paired["baselines"]:
            for scenario in paired["scenarios"]:
                values = [rows[seed]["baseline_scenarios"].get(name, {}).get(scenario) for seed in seeds]
                table.append(f"| {name} | {scenario} | " + " | ".join(cell("operating_point_recall", v) for v in values) + f" | {_fmt('operating_point_recall', values)} |")
        table += ["", "Baselines present: " + "; ".join(f"{name} on seeds {seeds_of}" for name, seeds_of in have.items()) + "."]
    (root / "seed_statistics.json").write_text(
        json.dumps({"seeds": seeds, "per_seed": {str(k): v for k, v in rows.items()}, "summary": summary,
                    "mean_std": {name: _fmt(name, [rows[seed][name] for seed in seeds]) for name in numeric},
                    "paired_baselines": paired["summary"], "paired_baseline_scenarios": paired["scenario_summary"]},
                   ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    text = "\n".join(table) + "\n"
    (root / "seed_statistics.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def _baseline_rows(seed_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """`({baseline: {metric: value}}, {baseline: {scenario: event_recall}})` of one seed's paired baselines."""
    path = seed_dir / "baseline_comparison.json"
    if not path.exists():
        return {}, {}
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from zt_engine.eval.baselines import ALL_BASELINES  # noqa: E402  (the file also carries T01's own rows for its table)

    # Include external pure-ML baselines and their counterfactual `*_plus_gates` rows (exclude T01 itself).
    raw_baselines = json.loads(path.read_text(encoding="utf-8")).get("baselines", {})
    baselines = {
        name: entry
        for name, entry in raw_baselines.items()
        if name in ALL_BASELINES or (name.endswith("_plus_gates") and name.removesuffix("_plus_gates") in ALL_BASELINES)
    }
    # T01 nests its test slice one level deeper (`test.malicious_event.roc_auc`) than a baseline entry does,
    # and baselines store unseen cold-start FPR under `test_unseen_users_cold_start.blocked_at_operating_point.fpr`.
    metrics = {name: (where[:1] + where[2:] if where[1] == "malicious_event" else where) for name, where in HEADLINE}

    def _extract(entry: dict[str, Any], metric: str, where: tuple[Any, ...]) -> Any:
        val = _get(entry, where)
        if val is None and metric == "unseen_benign_block_rate":
            val = _get(entry, ("test_unseen_users_cold_start", "blocked_at_operating_point", "fpr"))
        return val

    return (
        {name: {metric: _extract(entry, metric, where) for metric, where in metrics.items()} for name, entry in baselines.items()},
        {name: {key: (value or {}).get("event_recall") for key, value in (entry.get("per_scenario") or {}).items()} for name, entry in baselines.items()},
    )


def _paired_rows(rows: dict[int, dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    """Mean +/- std over seeds of every paired baseline, next to the same statistics of T01."""
    names = sorted({name for seed in seeds for name in rows[seed]["baselines"]})
    scenarios = sorted({key for seed in seeds for name in rows[seed]["baseline_scenarios"] for key in rows[seed]["baseline_scenarios"][name]})
    summary = {
        name: {
            metric: {"per_seed": {str(seed): rows[seed]["baselines"].get(name, {}).get(metric) for seed in seeds},
                     "mean_std": _fmt(metric, [rows[seed]["baselines"].get(name, {}).get(metric) for seed in seeds])}
            for metric, _ in HEADLINE
        }
        for name in names
    }
    scenario_summary = {
        name: {
            key: {"per_seed": {str(seed): rows[seed]["baseline_scenarios"].get(name, {}).get(key) for seed in seeds},
                  "mean_std": _fmt("operating_point_recall", [rows[seed]["baseline_scenarios"].get(name, {}).get(key) for seed in seeds])}
            for key in scenarios
        }
        for name in names
    }
    return {"baselines": names, "scenarios": scenarios, "summary": summary, "scenario_summary": scenario_summary}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the pipeline over several seeds in isolated processes and aggregate.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, required=True, help="Base config (algorithm parameters are copied unchanged).")
        sub.add_argument("--root", type=Path, required=True, help="Output root; each seed lives in <root>/seed<N>.")
        sub.add_argument("--seeds", required=True, help="Comma-separated seeds, e.g. 42,2025,3407")
        sub.add_argument("--base-dir", type=Path, default=ROOT, help="Project root the config paths resolve against.")
        if name == "run":
            sub.add_argument("--skip-ablation-b", action="store_true", help="Pass --skip-ablation-b to every seed run.")
            sub.add_argument("--reuse", action="append", default=[], metavar="SEED=DIR", help="Record a finished run for SEED instead of running it.")
            sub.add_argument(
                "--baselines", default="", metavar="LIST",
                help="Comma-separated baselines re-run after each new seed on its own holdout (paired scores), e.g. isolation_forest,isfl_ae.",
            )
    collect = commands.add_parser("collect")
    collect.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return {"plan": command_plan, "run": command_run, "collect": command_collect}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
