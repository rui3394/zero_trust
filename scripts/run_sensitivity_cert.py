"""Hyper-parameter sensitivity: one factor at a time around the sealed default.

    python scripts/run_sensitivity_cert.py plan    --config configs/colab_t4_full_r62.yaml --root outputs/sens_r62_v20
    python scripts/run_sensitivity_cert.py run     --root outputs/sens_r62_v20 [--only eval|fit] [--skip-ablation-b] [--checkpoint CKPT]
    python scripts/run_sensitivity_cert.py collect --root outputs/sens_r62_v20 [--reference outputs/colab_t4_full_r62_v20]

Every point of the grid (`configs/sensitivity_grid.yaml`) replaces the value of one knob and leaves
everything else as in the base config, so the base run itself is the reference row. Two classes:

* `eval_time` - knobs consumed only after the channels are fitted (the fusion law, the U2 session
  accumulator, the gate budget, the policy thresholds): each point is re-calibrated on the
  validation split from the saved reference checkpoint (`TrustPipeline.recalibrate`). One worker
  process channel-scores the stream once and shares it; nothing is re-trained.
* `fit_time` - training knobs (the M3 shrinkage, the M5 tail, the joint forest): one full isolated
  fit per point, resumable, the same mechanics as the multi-seed driver.

`collect` writes one table per knob (`sensitivity.md` / `sensitivity.json`, and `sensitivity.png`
when matplotlib is available) with the default row first, read from the finished base run named by
`--reference` (default: the base config's output directory), which is never re-run.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "scripts"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

from run_seeds_cert import SHARES, _get  # noqa: E402  (the headline metrics have one definition)
from zt_engine.pipeline import is_evaluation_time  # noqa: E402

DEFAULT_GRID = ROOT / "configs" / "sensitivity_grid.yaml"
CLASSES = ("eval_time", "fit_time")
POINT_FILE = "sensitivity_point.json"
TABLE: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("roc_auc", ("test", "malicious_event", "roc_auc")),
    ("pr_auc", ("test", "malicious_event", "pr_auc")),
    ("recall_at_fpr_0.001", ("test", "malicious_event", "recall_at_fpr_0.001")),
    ("recall_at_fpr_0.01", ("test", "malicious_event", "recall_at_fpr_0.01")),
    ("operating_point_recall", ("test", "malicious_event", "blocked_at_operating_point", "recall")),
    ("operating_point_fpr", ("test", "malicious_event", "blocked_at_operating_point", "fpr")),
    ("unseen_benign_block_rate", ("test_unseen_users_cold_start", "benign_block_rate")),
    ("itadmin_cross_host_logon_fb", ("test_false_block_rates", "benign_itadmin_cross_host_logon", "false_block_rate")),
    ("btce_pre_exfil_rate", ("pre_exfiltration_lead_time", "overall", "pre_exfil_rate")),
)
PERCENT = frozenset(SHARES)  # metrics that are shares, reported in percent
LABELS = {
    "pr_auc": "PR-AUC",
    "recall_at_fpr_0.001": "R@0.1% (%)",
    "recall_at_fpr_0.01": "R@1% (%)",
    "itadmin_cross_host_logon_fb": "ITAdmin cross-host false block (%)",
}


# ------------------------------------------------------------------ nested configs
def get_path(config: dict[str, Any], path: str) -> Any:
    node: Any = config
    for key in path.split("."):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def set_path(config: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    node: Any = config
    for key in keys[:-1]:
        if isinstance(node, list):
            node = node[int(key)]
        else:
            node = node.setdefault(key, {})
    if isinstance(node, list):
        node[int(keys[-1])] = value
    else:
        node[keys[-1]] = value


def with_override(config: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    """A deep copy of the config with one knob replaced."""
    out = copy.deepcopy(config)
    set_path(out, path, value)
    return out


def slug(value: Any) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


# ------------------------------------------------------------------ plan
def load_grid(path: Path) -> dict[str, dict[str, list[Any]]]:
    """The grid file, every knob checked against the class it is listed under."""
    grid = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = sorted(set(grid) - set(CLASSES))
    if unknown:
        raise SystemExit(f"{path.name}: unknown class {unknown}; the classes are {list(CLASSES)}")
    for klass, knobs in grid.items():
        if not isinstance(knobs, dict):
            raise SystemExit(f"{path.name}: `{klass}` must map every knob to a list of values")
        for knob, values in knobs.items():
            if not isinstance(values, list) or not values:
                raise SystemExit(f"{path.name}: {klass}.{knob} needs a non-empty list of values")
            after_fit = is_evaluation_time(tuple(str(key) for key in knob.split(".")))
            if klass == "eval_time" and not after_fit:
                raise SystemExit(f"{path.name}: `{knob}` is consumed while fitting; list it under fit_time")
            if klass == "fit_time" and after_fit:
                raise SystemExit(f"{path.name}: `{knob}` is consumed after the fit; list it under eval_time (no refit needed)")
    return grid


def build_plan(
    base: dict[str, Any], grid: dict[str, dict[str, list[Any]]], *, base_config: Path, base_dir: Path, root: Path,
    checkpoint: Path | None = None, reference: Path | None = None,
) -> dict[str, Any]:
    """The points to run: every grid value that differs from the value the base config gives its knob."""
    try:
        relative_root = root.relative_to(base_dir).as_posix()
    except ValueError:  # the root lies outside the project: absolute paths
        relative_root = root.as_posix()
    points: list[dict[str, Any]] = []
    for klass, knobs in grid.items():
        for knob, values in knobs.items():
            try:
                default = get_path(base, knob)
            except (KeyError, IndexError, TypeError):
                raise SystemExit(f"`{knob}` is not set in {base_config.name}: give it an explicit default there first")
            for value in values:
                if value == default:
                    print(f"[sensitivity] {knob} = {value!r} is the default itself: not a point", flush=True)
                    continue
                name = f"{klass}__{knob}__{slug(value)}"
                points.append(
                    {"class": klass, "knob": knob, "value": value, "default": default, "dir": name, "outputs": f"{relative_root}/{name}"}
                )
    return {
        "base_config": str(base_config), "grid": grid,
        "checkpoint": str(checkpoint or base_dir / base["outputs"]["checkpoints_dir"] / "trust_pipeline.pt"),
        "reference": str(reference or base_dir / base["outputs"]["dir"]),
        "points": points,
    }


def load_plan(root: Path) -> dict[str, Any]:
    path = root / "plan.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `plan` first")
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(args: argparse.Namespace) -> tuple[Path, Path]:
    """(root, base_dir) as absolute paths; relative ones hang off the project root."""
    base_dir = args.base_dir if args.base_dir.is_absolute() else ROOT / args.base_dir
    root = args.root if args.root.is_absolute() else base_dir / args.root
    return root, base_dir


def _absolute(path: Path, base: Path) -> Path:
    return path if path.is_absolute() else base / path


def command_plan(args: argparse.Namespace) -> int:
    root, base_dir = _resolve(args)
    config_path = _absolute(args.config, base_dir)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    grid = load_grid(_absolute(args.grid, ROOT))
    plan = build_plan(
        base, grid, base_config=config_path, base_dir=base_dir, root=root,
        checkpoint=_absolute(args.checkpoint, base_dir) if args.checkpoint else None,
        reference=_absolute(args.reference, base_dir) if args.reference else None,
    )
    root.mkdir(parents=True, exist_ok=True)
    for point in plan["points"]:
        if point["class"] != "fit_time":
            continue
        point_dir = root / point["dir"]
        point_dir.mkdir(parents=True, exist_ok=True)
        config = with_override(base, point["knob"], point["value"])
        config["outputs"] = {"dir": point["outputs"], "checkpoints_dir": f"checkpoints/{root.name}/{point['dir']}"}
        (point_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (root / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sensitivity] checkpoint: {plan['checkpoint']}\n[sensitivity] reference run: {plan['reference']}")
    for point in plan["points"]:
        print(f"[sensitivity] {point['class']:9s} {point['knob']} = {point['value']!r} (default {point['default']!r}) -> {root / point['dir']}")
    print(f"[sensitivity] {len(plan['points'])} points; plan written to {root / 'plan.json'}", flush=True)
    return 0


# ------------------------------------------------------------------ run
def _stream(command: list[str], log_path: Path) -> int:
    """Run a project script, mirror its output into a log and return its exit code."""
    print(f"[sensitivity] {' '.join(command)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        log.flush()
        return process.wait()


def command_run(args: argparse.Namespace) -> int:
    root, base_dir = _resolve(args)
    points = [point for point in load_plan(root)["points"] if args.only in (None, point["class"])]
    failed: list[str] = []
    todo = [point for point in points if point["class"] == "eval_time" and not (root / point["dir"] / POINT_FILE).exists()]
    if todo:
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "eval-worker", "--plan", str(root / "plan.json"), "--base-dir", str(base_dir)]
        if args.checkpoint:
            command += ["--checkpoint", str(_absolute(args.checkpoint, base_dir))]
        if _stream(command, root / "eval_worker.log"):
            failed += [point["dir"] for point in todo if not (root / point["dir"] / POINT_FILE).exists()]
    for point in (point for point in points if point["class"] == "fit_time"):
        point_dir = root / point["dir"]
        if (point_dir / "mvp_metrics.json").exists():
            print(f"[sensitivity] {point['dir']}: already complete, skipping", flush=True)
            continue
        config_path = point_dir / "config.yaml"
        if not config_path.exists():
            raise SystemExit(f"{config_path} is missing: run `plan` first")
        command = [sys.executable, "-u", str(ROOT / "scripts" / "train_and_eval_mvp.py"), "--config", str(config_path), "--base-dir", str(base_dir)]
        if args.skip_ablation_b:
            command.append("--skip-ablation-b")
        if _stream(command, point_dir / "run.log") or not (point_dir / "mvp_metrics.json").exists():
            failed.append(point["dir"])
            print(f"[sensitivity] {point['dir']} FAILED (re-run the same command to retry)", flush=True)
        else:
            print(f"[sensitivity] {point['dir']} done", flush=True)
    if failed:
        print(f"[sensitivity] failed points: {failed} (re-run the same command to retry only these)", flush=True)
        return 1
    return 0


def command_eval_worker(args: argparse.Namespace) -> int:
    """Every pending evaluation-time point of the plan in this process: one stream, one channel scoring."""
    from zt_engine.eval.metrics import to_jsonable
    from zt_engine.pipeline import TrustPipeline, evaluate_cert, load_cert_stream, load_config, prepare_cert

    plan_path = Path(args.plan).resolve()
    root, base_dir = plan_path.parent, Path(args.base_dir).resolve()
    plan = load_plan(root)
    todo = [point for point in plan["points"] if point["class"] == "eval_time" and not (root / point["dir"] / POINT_FILE).exists()]
    if not todo:
        print("[sensitivity] every evaluation-time point is already done", flush=True)
        return 0
    config = load_config(plan["base_config"])
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else Path(plan["checkpoint"])
    if not checkpoint.exists():
        raise SystemExit(f"the reference checkpoint {checkpoint} does not exist: run the base config first")
    cert, topology = load_cert_stream(config, base_dir, base_dir / config["processed_data"]["vocab_maps_json"])
    prepared = prepare_cert(cert, config, topology_source=topology)
    del cert, topology
    gc.collect()
    reference = TrustPipeline.load(checkpoint)
    scored = None  # the channel scores of the stream: computed by the first point, shared by the rest
    for point in todo:
        started = time.perf_counter()
        pipe = reference.recalibrate(with_override(config, point["knob"], point["value"]), prepared, scored=scored)
        scored = pipe._score_context()
        results = evaluate_cert(pipe, prepared)
        results.update(
            knob=point["knob"], value=point["value"], default=point["default"], point_class="eval_time",
            checkpoint=str(checkpoint), base_config=plan["base_config"], recalibration_seconds=time.perf_counter() - started,
        )
        out_dir = root / point["dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / POINT_FILE).write_text(json.dumps(to_jsonable(results), ensure_ascii=False, indent=2), encoding="utf-8")
        test = results["test"]["malicious_event"]
        print(
            f"[sensitivity] {point['dir']}: roc_auc={test['roc_auc']:.4f} pr_auc={test['pr_auc']:.4f} "
            f"R@0.1%={100 * test['recall_at_fpr_0.001']:.2f}% R@1%={100 * test['recall_at_fpr_0.01']:.2f}% "
            f"({time.perf_counter() - started:,.0f}s)",
            flush=True,
        )
    return 0


# ------------------------------------------------------------------ collect
def _point_metrics(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    results = json.loads(path.read_text(encoding="utf-8"))
    row: dict[str, Any] = {name: _get(results, path_) for name, path_ in TABLE}
    row["per_scenario"] = {key: value.get("event_recall") for key, value in (results.get("per_scenario") or {}).items()}
    return row


def collect_rows(root: Path, reference: Path | None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Finished points grouped by knob, plus the pending point directories."""
    plan = load_plan(root)
    rows: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for point in plan["points"]:
        metrics = _point_metrics(root / point["dir"] / (POINT_FILE if point["class"] == "eval_time" else "mvp_metrics.json"))
        if metrics is None:
            pending.append(point["dir"])
            continue
        block = rows.setdefault(point["knob"], {"class": point["class"], "default": point["default"], "default_metrics": None, "points": []})
        block["points"].append({"value": point["value"], "dir": point["dir"], **metrics})
    # The base run moved no knob, so it is the default row of every knob.
    default_metrics = _point_metrics(Path(reference or plan["reference"]) / "mvp_metrics.json")
    for block in rows.values():
        block["default_metrics"] = default_metrics
    return rows, pending


def _cell(name: str, value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.2f}%" if name in PERCENT else f"{value:.4f}"


def plot(rows: dict[str, dict[str, Any]], path: Path) -> bool:
    """One panel per numeric knob: the ranking metrics (left axis) and the ITAdmin false-block rate (right)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[sensitivity] matplotlib is not installed: no figure", flush=True)
        return False
    knobs = [
        knob for knob, block in rows.items() if block["points"] and all(isinstance(row["value"], (int, float)) for row in block["points"])
    ]
    if not knobs:
        return False
    ncols = min(3, len(knobs))
    fig, axes = plt.subplots(-(-len(knobs) // ncols), ncols, figsize=(5.6 * ncols, 4.0 * -(-len(knobs) // ncols)), squeeze=False)
    for ax, knob in zip(axes.flat, knobs):
        block = rows[knob]
        table = list(block["points"]) + ([{"value": block["default"], **block["default_metrics"]}] if block["default_metrics"] else [])
        table.sort(key=lambda row: row["value"])
        xs = [row["value"] for row in table]
        for name in ("pr_auc", "recall_at_fpr_0.001", "recall_at_fpr_0.01"):
            ys = [row.get(name) for row in table]
            if any(y is not None for y in ys):
                ax.plot(xs, [np.nan if y is None else 100.0 * y if name in PERCENT else y for y in ys], marker="o", label=LABELS[name])
        ax.set_xlabel(f"{knob.split('.')[-1]}  ({knob})")
        ax.set_ylabel("test")
        right = [row.get("itadmin_cross_host_logon_fb") for row in table]
        if any(y is not None for y in right):
            twin = ax.twinx()
            twin.plot(xs, [np.nan if y is None else 100.0 * y for y in right], marker="s", linestyle="--", color="tab:red", label=LABELS["itadmin_cross_host_logon_fb"])
            twin.set_ylabel("false block (%)")
        if len(xs) > 1 and min(xs) > 0 and max(xs) / min(xs) > 50:
            ax.set_xscale("log")
        if block["default_metrics"]:
            ax.axvline(block["default"], color="grey", linestyle=":", linewidth=1.0)
    handles, names = [], []
    for axis in fig.get_axes():
        for handle, name in zip(*axis.get_legend_handles_labels()):
            if name not in names:
                handles.append(handle)
                names.append(name)
    if handles:
        fig.legend(handles, names, loc="upper center", ncol=len(names))
    fig.tight_layout(rect=(0, 0, 1, 0.94) if handles else None)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def command_collect(args: argparse.Namespace) -> int:
    root = args.root if args.root.is_absolute() else ROOT / args.root
    reference = args.reference if args.reference is None or args.reference.is_absolute() else ROOT / args.reference
    rows, pending = collect_rows(root, reference)
    if not rows:
        raise SystemExit(f"no finished sensitivity point under {root}")
    reference_name = str(reference or load_plan(root)["reference"])
    scenarios = sorted({key for block in rows.values() for row in block["points"] for key in row["per_scenario"]})
    columns = [name for name, _ in TABLE]
    swing: dict[str, dict[str, Any]] = {}
    lines = [
        f"# Hyper-parameter sensitivity ({root.name}; one factor at a time, the base run is the reference row)",
        "",
        f"Reference run, every knob at its default: `{reference_name}`",
        "",
    ]
    for knob, block in rows.items():
        table = ([{"value": block["default"], **block["default_metrics"]}] if block["default_metrics"] else []) + list(block["points"])
        table.sort(key=lambda row: row["value"])
        header = ["value", *columns, *scenarios]
        lines += [f"## `{knob}` ({block['class']}; default {block['default']!r})", "", "| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
        for row in table:
            is_default = "dir" not in row
            cells = [f"**{slug(row['value'])}** (default)" if is_default else slug(row["value"])]
            cells += [_cell(name, row.get(name)) for name in columns]
            cells += [_cell("operating_point_recall", (row.get("per_scenario") or {}).get(key)) for key in scenarios]
            lines.append("| " + " | ".join(cells) + " |")
        swing[knob] = {}
        for name in columns:  # the range a knob moves a metric over (the default included)
            values = [row[name] for row in table if isinstance(row.get(name), (int, float))]
            swing[knob][name] = {"min": min(values), "max": max(values)} if values else None
        lines.append("")
    if pending:
        lines += ["Pending points (not run yet): " + ", ".join(pending), ""]
    text = "\n".join(lines) + "\n"
    (root / "sensitivity.md").write_text(text, encoding="utf-8")
    (root / "sensitivity.json").write_text(
        json.dumps({"reference": reference_name, "rows": rows, "swing": swing, "pending": pending}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if plot(rows, root / "sensitivity.png"):
        print(f"[sensitivity] figure: {root / 'sensitivity.png'}", flush=True)
    print(text)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyper-parameter sensitivity: one factor at a time around the sealed default.")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Write plan.json and the config of every fit-time point.")
    plan.add_argument("--config", type=Path, required=True, help="Base config; every point copies it and changes one knob.")
    plan.add_argument("--root", type=Path, required=True, help="Output root; each point lives in <root>/<class>__<knob>__<value>.")
    plan.add_argument("--grid", type=Path, default=DEFAULT_GRID, help="Grid file (default configs/sensitivity_grid.yaml).")
    plan.add_argument("--base-dir", type=Path, default=ROOT, help="Project root the config paths resolve against.")
    plan.add_argument("--checkpoint", type=Path, help="Reference checkpoint of the evaluation-time points (default: the base config's).")
    plan.add_argument("--reference", type=Path, help="Finished base run whose mvp_metrics.json is the default row (default: the base config's).")
    run = commands.add_parser("run", help="Run the pending points; finished ones are skipped.")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--base-dir", type=Path, default=ROOT, help="Project root the config paths resolve against.")
    run.add_argument("--only", choices=CLASSES, help="Run one class of points only.")
    run.add_argument("--skip-ablation-b", action="store_true", help="Pass --skip-ablation-b to every fit-time point.")
    run.add_argument("--checkpoint", type=Path, help="Overrides the plan's checkpoint for the evaluation-time points.")
    collect = commands.add_parser("collect", help="Aggregate the finished points next to the reference run.")
    collect.add_argument("--root", type=Path, required=True)
    collect.add_argument("--reference", type=Path, help="Finished base run used as the default row (default: the plan's reference).")
    worker = commands.add_parser("eval-worker", help="Internal: every pending evaluation-time point, in this process.")
    worker.add_argument("--plan", type=Path, required=True)
    worker.add_argument("--base-dir", type=Path, default=ROOT, help="Project root the config paths resolve against.")
    worker.add_argument("--checkpoint", type=Path, help="Overrides the plan's checkpoint.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return {"plan": command_plan, "run": command_run, "eval-worker": command_eval_worker, "collect": command_collect}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
