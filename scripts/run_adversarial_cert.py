"""Adversarial suite on the CERT stream: poisoning curves and EG6 cover / slow evasion (paper Table 5).

    python scripts/run_adversarial_cert.py run --config configs/colab_t4_full.yaml --root outputs/adversarial_r52_v20 --set main
    python scripts/run_adversarial_cert.py run --config ... --root ... --conditions evade:slow,evade:cover,evade:slow+cover --resume
    python scripts/run_adversarial_cert.py collect --root outputs/adversarial_r52_v20

Every condition is one isolated worker process (so the memory of the previous one is returned to the
OS): it loads the canonical stream, applies the manipulation *before* `prepare_cert` (host ownership,
causal context, M3 sequences and session risk are therefore recomputed on the manipulated stream)
and evaluates T01, IsolationForest and ISFL-AE on it. Nothing is re-trained per insider: at a given
ratio every seen test insider is poisoned in the same fit.

Poisoning edits the training period, so every `poison:*` / `global:*` condition fits all three models
on its own stream. Evasion edits the test period only: the `clean` condition (always run first) keeps
its fitted models under `<root>/clean/`, and `evade:*` re-scores exactly those on the manipulated
stream - M3, the forests and ISFL-AE are not re-trained, so the evasion rows differ from `clean` by the
manipulation alone and not by training noise. Conditions already written under the root are skipped
(`--resume`).
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.eval.adversarial import CONDITION_SETS  # noqa: E402

HEADLINE: tuple[str, ...] = ("roc_auc", "pr_auc", "recall_at_fpr_0.001", "recall_at_fpr_0.005", "recall_at_fpr_0.01", "recall_at_fpr_0.05")
METHODS: tuple[str, ...] = ("t01", "isolation_forest", "isfl_ae")
NAMES = {"t01": "T01 V2.0 (ours)", "isolation_forest": "IsolationForest", "isfl_ae": "ISFL-AE (TIFS'26)"}
# What the `clean` condition leaves under <root>/clean/ for the evasion conditions to re-score.
CLEAN_FIT = {"t01": "trust_pipeline.pt", "encoder": "encoder.pkl", "isolation_forest": "isolation_forest.pkl", "isfl_ae": "isfl_ae.pt"}
FIT_SOURCE = {"own": "fitted on this condition's stream", "clean": "the `clean` condition's fitted models, re-scored (no re-training)"}


def _tag(condition: str) -> str:
    return condition.replace(":", "_").replace("+", "_")


def _result_path(root: Path, condition: str) -> Path:
    return root / f"condition_{_tag(condition)}.parquet.json"


def _is_evasion(condition: str) -> bool:
    return condition.startswith("evade:")


def _clean_fit_ready(root: Path, *, baselines: bool = True) -> bool:
    """Whether the `clean` condition left the fitted models the evasion conditions re-score."""
    names = CLEAN_FIT.values() if baselines else (CLEAN_FIT["t01"],)
    return all((root / "clean" / name).exists() for name in names)


def _load(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle)


def _percent(value: Any) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def _insiders_detected(insider_of_keyed: Any, blocked_of_keyed: Any) -> str:
    insiders = sorted(set(insider_of_keyed))
    hit = sum(1 for user in insiders if any(b and i == user for b, i in zip(blocked_of_keyed, insider_of_keyed)))
    return f"{hit}/{len(insiders)}" if insiders else "n/a"


def command_worker(args: argparse.Namespace) -> int:
    import torch

    from zt_engine.etl.build_parquet import load_canonical
    from zt_engine.eval.adversarial import apply_condition, keyed_test_mask
    from zt_engine.eval.baselines import (
        CausalTabularEncoder,
        IsflAeFit,
        IsolationForestFit,
        evaluate_baseline_risk,
        run_isfl_ae,
        run_isolation_forest,
        score_isfl_ae,
    )
    from zt_engine.eval.metrics import peak_memory_mb, to_jsonable
    from zt_engine.eval.statistics import test_score_frame, write_test_scores
    from zt_engine.models.base import insider_identity
    from zt_engine.pipeline import TrustPipeline, evaluate_cert, load_config, prepare_cert

    base, root = args.base_dir, args.root
    root.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    seed = int(config["project"].get("seed", 42))
    proc = config["processed_data"]
    if Path(proc["cert_parquet"]).name != Path(proc["cert_full_parquet"]).name:
        raise SystemExit("adversarial runs need the full stream: `cert_parquet` must be the canonical (full) Parquet")
    evasion, clean_dir = _is_evasion(args.condition), root / "clean"
    if evasion and not _clean_fit_ready(root, baselines=not args.skip_baselines):
        wanted = CLEAN_FIT.values() if not args.skip_baselines else (CLEAN_FIT["t01"],)
        missing = [name for name in wanted if not (clean_dir / name).exists()]
        raise SystemExit(
            f"`{args.condition}` re-scores the models fitted under `clean`, but {clean_dir} lacks {missing}: "
            "run the `clean` condition first (or again, if its result predates this script version)"
        )
    started = time.perf_counter()
    frame = load_canonical(base / proc["cert_parquet"], base / proc["vocab_maps_json"])
    frame, stats = apply_condition(frame, config, args.condition, seed=seed)
    print(f"[adversarial] {args.condition}: {json.dumps(to_jsonable(stats), ensure_ascii=False)[:600]}", flush=True)
    prepared = prepare_cert(frame, config)
    del frame
    gc.collect()

    # Evasion changes the test period only: the model is the clean condition's, not a fresh fit.
    if evasion:
        pipe = TrustPipeline.load(clean_dir / CLEAN_FIT["t01"]).attach(prepared)
    else:
        pipe = TrustPipeline(config).fit(prepared)
        if args.condition == "clean":
            pipe.save(clean_dir / CLEAN_FIT["t01"])
    results, scores = evaluate_cert(pipe, prepared, keep_test_scores=True)
    test_df = prepared.splits.test
    keyed = keyed_test_mask(test_df, config)
    out: dict[str, Any] = {
        "condition": args.condition,
        "manipulation": stats,
        "model_fit": FIT_SOURCE["clean" if evasion else "own"],
        "t01": {
            **{k: results["test"]["malicious_event"].get(k) for k in HEADLINE},
            "positives": int(keyed.sum()),
            "insiders_detected": _insiders_detected(scores["insider"].to_numpy()[keyed], scores["blocked"].to_numpy()[keyed]),
            "user_detection_rate_at_operating_point": results["pre_exfiltration_lead_time"]["overall"]["user_detection_rate"],
            "per_scenario": results["per_scenario"],
            "test_insiders": results["splits"]["test_insiders"],
            "fit_seconds": None if evasion else results["fit_seconds"],
            "fit_source": "clean" if evasion else "own",
        },
    }
    write_test_scores(root / "scores" / f"t01_{_tag(args.condition)}.parquet", scores)
    del scores
    pipe._ctx_scored = None
    pipe._ctx_frame = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.skip_baselines:
        # The tabular matrix comes from the same train-fitted encoder for every method and condition.
        encoder_path = clean_dir / CLEAN_FIT["encoder"]
        if evasion:
            encoder = _load(encoder_path)
        else:
            encoder = CausalTabularEncoder().fit(prepared.splits.train)
            if args.condition == "clean":
                _dump(encoder, encoder_path)
        x_all = encoder.transform(prepared.ctx)
        is_small = len(prepared.splits.train) < 300_000
        target_val_fpr = float(config.get("calibration", {}).get("target_val_fpr", 0.01))
        device_name = str(config["project"].get("device", "auto"))
        test_idx = test_df.index.to_numpy()
        for name in ("isolation_forest", "isfl_ae"):
            fit_source = "clean" if evasion else "own"
            fit_s = 0.0  # nothing is fitted when the clean model is re-scored
            if name == "isolation_forest":
                if evasion:
                    fitted = IsolationForestFit.load(clean_dir / CLEAN_FIT[name])
                    t1 = time.perf_counter()
                    risk = fitted.score(x_all)
                    score_s = time.perf_counter() - t1
                else:
                    risk, fit_s, score_s, fitted = run_isolation_forest(prepared, x_all, seed=seed, return_fit=True)
                    if args.condition == "clean":
                        fitted.save(clean_dir / CLEAN_FIT[name])
            else:
                if evasion:
                    fitted = IsflAeFit.load(clean_dir / CLEAN_FIT[name], device_name=device_name)
                    uid_all = fitted.user_ids(prepared.ctx)
                    t1 = time.perf_counter()
                    risk = score_isfl_ae(fitted, x_all, uid_all, device_name=device_name)
                    score_s = time.perf_counter() - t1
                else:
                    risk, fit_s, score_s, fitted = run_isfl_ae(
                        prepared, x_all, device_name=device_name, seed=seed,
                        stage1_epochs=6 if is_small else 10, stage2_epochs=5 if is_small else 8, return_fit=True,
                    )
                    if args.condition == "clean":
                        fitted.save(clean_dir / CLEAN_FIT[name])
            del fitted
            entry = evaluate_baseline_risk(name, risk, prepared, fit_seconds=fit_s, score_seconds=score_s, target_val_fpr=target_val_fpr)
            blocked = risk[test_idx][keyed] >= entry["threshold_at_val_1pct_fpr"]
            insider_of_keyed = insider_identity(test_df)[keyed]
            out[name] = {
                **{k: entry["test"].get(k) for k in HEADLINE},
                "insiders_detected": _insiders_detected(insider_of_keyed, blocked),
                "fit_seconds": fit_s if fit_source == "own" else None,
                "score_seconds": score_s,
                "fit_source": fit_source,
            }
            write_test_scores(
                root / "scores" / f"{name}_{_tag(args.condition)}.parquet",
                test_score_frame(test_df, {"score": risk[test_idx]}),
            )
            del risk
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del x_all
    out["peak_memory_mb"] = peak_memory_mb()
    out["elapsed_seconds"] = time.perf_counter() - started
    _result_path(root, args.condition).write_text(json.dumps(to_jsonable(out), ensure_ascii=False, indent=2), encoding="utf-8")
    line = " | ".join(f"{NAMES[m]} AUC={out[m]['roc_auc']:.4f} R@1%={_percent(out[m]['recall_at_fpr_0.01'])}" for m in METHODS if m in out)
    print(f"[adversarial] done {args.condition} in {out['elapsed_seconds'] / 60:.1f} min, peak {out['peak_memory_mb']:.0f} MB | {line}", flush=True)
    return 0


def planned_conditions(sets: list[str], extra: str, root: Path, *, resume: bool, baselines: bool = True) -> list[str]:
    """The conditions still to run, in order: `clean` first whenever an evasion condition is among them."""
    conditions = [condition for name in sets for condition in CONDITION_SETS[name]]
    conditions += [part.strip() for part in extra.split(",") if part.strip()]
    if not conditions:
        raise SystemExit("no condition: give --set main|appendix|evasion and/or --conditions")
    conditions = list(dict.fromkeys(conditions))
    needs_clean = any(_is_evasion(c) for c in conditions)
    if needs_clean and "clean" not in conditions:
        conditions.insert(0, "clean")  # the evasion conditions re-score the models fitted under `clean`
    if resume:
        # `clean` only counts as done when its fitted models are on disk too (they postdate its first results).
        def complete(condition: str) -> bool:
            return _result_path(root, condition).exists() and (
                condition != "clean" or not needs_clean or _clean_fit_ready(root, baselines=baselines)
            )

        done = [c for c in conditions if complete(c)]
        conditions = [c for c in conditions if c not in done]
        if done:
            print(f"[adversarial] resuming: {done} already complete", flush=True)
    return conditions


def command_run(args: argparse.Namespace) -> int:
    conditions = planned_conditions(args.set, args.conditions, args.root, resume=args.resume, baselines=not args.skip_baselines)
    (args.root / "scores").mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for condition in conditions:
        command = [sys.executable, "-u", str(ROOT / "scripts" / "run_adversarial_cert.py"), "worker", "--condition", condition,
                   "--config", str(args.config), "--root", str(args.root), "--base-dir", str(args.base_dir)]
        if args.skip_baselines:
            command.append("--skip-baselines")
        print(f"[adversarial] === {condition} ===", flush=True)
        with (args.root / f"condition_{_tag(condition)}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        if code or not _result_path(args.root, condition).exists():
            failed.append(condition)
            print(f"[adversarial] {condition} FAILED (exit code {code})", flush=True)
    if failed:
        print(f"[adversarial] failed conditions: {failed} (re-run the same command with --resume to retry only these)", flush=True)
        return 1
    return command_collect(args)


def command_collect(args: argparse.Namespace) -> int:
    results = {}
    for path in sorted(args.root.glob("condition_*.parquet.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        results[record["condition"]] = record
    if not results:
        raise SystemExit(f"no finished condition under {args.root}")
    order = sorted(results, key=lambda c: (c != "clean", not c.startswith("poison:"), not c.startswith("global:"), c))
    lines = [
        f"# Adversarial suite ({args.root.name}) - poisoning curves and EG6 cover / slow evasion",
        "",
        "Same protocol as the main run for every condition (strict temporal split, val-calibrated thresholds, unseen users held out). "
        "`poison:ρ` = ρ of each *seen* test insider's own training-period events turned into rehearsals of their attack; "
        "`global:ρ` = ρ of every seen user's training-period events; `evade:*` = the attack at test time, one per day (`slow`) "
        "and/or wrapped in benign cover traffic (`cover`). The poisoning conditions fit T01, IsolationForest and ISFL-AE on "
        "the poisoned stream; the evasion conditions change the test period only and re-score the models fitted under `clean` "
        "(nothing is re-trained, so they differ from `clean` by the manipulation alone).",
        "",
        "| Condition | " + " | ".join(f"{NAMES[m]}: AUC · PR · R@0.1% · R@1% · insiders" for m in METHODS) + " | poisoned rows |",
        "| --- | " + " | ".join("---" for _ in range(len(METHODS) + 1)) + " |",
    ]
    for condition in order:
        record = results[condition]
        cells = []
        for method in METHODS:
            entry = record.get(method)
            cells.append(
                "n/a" if entry is None else
                f"{entry['roc_auc']:.4f} · {entry['pr_auc']:.4f} · {_percent(entry['recall_at_fpr_0.001'])} · {_percent(entry['recall_at_fpr_0.01'])} · {entry['insiders_detected']}"
            )
        rows = record["manipulation"].get("poisoned_rows", record["manipulation"].get("cover", {}).get("inserted_rows", 0))
        lines.append(f"| `{condition}` | " + " | ".join(cells) + f" | {rows} |")
    lines += ["", "## Model fit per condition", ""]
    for condition in order:
        lines.append(f"- `{condition}`: {results[condition].get('model_fit', FIT_SOURCE['own'])}")
    slow_lines: list[str] = []
    for condition in order:
        slow = results[condition]["manipulation"].get("slow")
        if not slow:
            continue
        pairs = slow.get("pairs_within_session_reset")
        if pairs is None:  # a result written before the pair counts existed
            slow_lines.append(f"- `{condition}`: slow evasion (per-insider steps in the result file)")
            continue
        steps = "; ".join(
            f"{user}: " + ", ".join(f"{month} {hours:.1f} h" for month, hours in item.get("spacing_hours_by_month", {}).items())
            for user, item in slow["insiders"].items()
        )
        slow_lines.append(
            f"- `{condition}`: consecutive keyed-event pairs inside the U2 session reset window "
            f"({slow.get('session_reset_gap_hours', 0):g} h): {pairs['before']}/{pairs['total']} before -> {pairs['after']}/{pairs['total']} after. "
            f"In-month steps: {steps}"
        )
    if slow_lines:
        lines += [
            "", "## Slow evasion: in-month steps and session linkage", "",
            "The step is the spacing the events are laid out at; the pairs are what the session-risk accumulator sees. "
            "Each event keeps its own time of day, so a few consecutive pairs can stay inside the reset window (clock wrap-around); they are counted, not forced apart.", "",
            *slow_lines,
        ]
    lines += ["", "## Seen test insiders poisoned (per condition)", ""]
    for condition in order:
        record = results[condition]["manipulation"]
        if record.get("insiders"):
            lines.append(f"- `{condition}`: " + "; ".join(
                f"{user}: {item['poisoned']}/{item['train_events']} training events (attack pool {item['keyed_test_events']})"
                for user, item in record["insiders"].items()
            ))
    lines += ["", "## Insiders in the test split by cold-start status", ""]
    for condition in order:
        insiders = results[condition]["t01"]["test_insiders"]
        lines.append(f"- `{condition}`: seen {', '.join(insiders['seen'])}; unseen {', '.join(insiders['unseen']) or 'none'}")
    (args.root / "adversarial_results.json").write_text(
        json.dumps({"order": order, "conditions": results}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    text = "\n".join(lines) + "\n"
    (args.root / "adversarial_results.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Poisoning curves and EG6 evasion of T01 vs IsolationForest / ISFL-AE.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "worker"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, required=True, help="Full-stream config (cert_parquet = canonical Parquet).")
        sub.add_argument("--root", type=Path, required=True, help="Output root for the conditions.")
        sub.add_argument("--base-dir", type=Path, default=ROOT, help="Project root the config paths resolve against.")
        sub.add_argument("--skip-baselines", action="store_true", help="T01 only (no IsolationForest / ISFL-AE).")
        if name == "run":
            sub.add_argument("--set", action="append", default=[], choices=sorted(CONDITION_SETS), help="A named condition set.")
            sub.add_argument("--conditions", default="", help="Extra comma-separated conditions, e.g. evade:slow+cover")
            sub.add_argument("--resume", action="store_true", help="Skip conditions whose result already exists.")
        else:
            sub.add_argument("--condition", required=True)
    collect = commands.add_parser("collect")
    collect.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    args.root = args.root if args.root.is_absolute() else ROOT / args.root
    if args.command != "collect":
        args.config = args.config if args.config.is_absolute() else ROOT / args.config
        args.base_dir = args.base_dir if args.base_dir.is_absolute() else ROOT / args.base_dir
    return args


def main() -> int:
    args = parse_args()
    return {"run": command_run, "worker": command_worker, "collect": command_collect}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
