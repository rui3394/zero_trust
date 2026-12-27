"""Significance tables of finished runs: user-level paired bootstrap CIs and DeLong's tests (Paper Table 4).

    python scripts/significance_cert.py --run outputs/colab_t4_full_r62_v20
    python scripts/significance_cert.py --root outputs/seeds_r62_v20          # every <root>/seed<N>/

Reads the per-event test scores each run persisted (`test_scores_t01.parquet` from `run_mvp`,
`test_scores_<baseline>.parquet` from `scripts/run_baselines_cert.py`), trains nothing, and writes
`significance.json` + `significance.md` next to them. T01 is the reference; every baseline present
is compared with it on the same test events.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.eval.baselines import BASELINE_DISPLAY_NAMES  # noqa: E402
from zt_engine.eval.metrics import to_jsonable  # noqa: E402
from zt_engine.eval.statistics import (  # noqa: E402
    load_run_scores,
    render_significance_md,
    significance_report,
)

REFERENCE = "t01"
REFERENCE_ML = "rcad_ml"
EXCLUDED = "excluding_scenario_2"  # r6.2: CMP2946's 70 keyed events are indistinguishable from routine USB use in the control plane


def score_columns(run_dir: Path, *, reference_ml: bool = False) -> dict[str, tuple[str, str]]:
    """`{method: (file, column)}` of every score file under `run_dir` (the engine's holds many columns)."""
    ours = run_dir / "test_scores_t01.parquet"
    if not ours.exists():
        raise SystemExit(f"{ours} is missing: the run did not persist its test scores (engine older than this script?)")
    if reference_ml:
        columns: dict[str, tuple[str, str]] = {REFERENCE_ML: (ours.name, "trust_session")}
    else:
        columns = {REFERENCE: (ours.name, "risk_rank")}
    for path in sorted(run_dir.glob("test_scores_*.parquet")):
        if path.name != ours.name:
            name = path.stem.removeprefix("test_scores_")
            if reference_ml and name.endswith("_plus_gates"):
                continue
            columns[name] = (path.name, "score")
    return columns


def report_one(
    run_dir: Path,
    *,
    resamples: int,
    seed: int,
    exclude_scenario: int | None = None,
    reference_ml: bool = False,
    workers: int = 1,
) -> dict:
    """Significance tables of one run; with `exclude_scenario`, a second set without that scenario's positives.

    The exclusion is meant for r6.2 only (`--exclude-scenario 2`: CMP2946). r5.2's scenario 2 is a
    mass scenario with many insiders, so it is never dropped by default.
    """
    ref_key = REFERENCE_ML if reference_ml else REFERENCE
    columns = score_columns(run_dir, reference_ml=reference_ml)
    scores = load_run_scores(run_dir, columns)
    if reference_ml:
        # Convert `trust_session` in [0, 1] to pure-ML risk = 1 - trust_session (zero hard gates).
        scores[ref_key] = 1.0 - scores[ref_key]
    started = time.perf_counter()
    report = significance_report(scores, reference=ref_key, n_resamples=resamples, seed=seed, workers=workers)
    report["methods"] = {
        name: {"file": file, "column": ("1 - trust_session" if (reference_ml and name == ref_key) else column)}
        for name, (file, column) in columns.items()
    }
    # The control plane is blind to CMP2946 (r6.2 scenario 2): the same tables without those events show what
    # every method does on the observable insiders, from the same persisted scores and without a refit.
    blind = np.zeros(len(scores), dtype=bool)
    if exclude_scenario is not None:
        blind = scores["malicious"].to_numpy(dtype=bool) & (scores["scenario"].to_numpy() == exclude_scenario)
    if blind.any():
        report[EXCLUDED] = significance_report(scores.loc[~blind], reference=ref_key, n_resamples=resamples, seed=seed, workers=workers)
        report[EXCLUDED]["scenario"] = int(exclude_scenario)
    report["seconds"] = time.perf_counter() - started
    stem = "significance_ml" if reference_ml else "significance"
    (run_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    ref_label = "RCAD-ML (ours, pure learning layer)" if reference_ml else "T01 (ours)"
    display = {ref_key: ref_label, **{k: v.replace("**", "") for k, v in BASELINE_DISPLAY_NAMES.items()}}
    text = render_significance_md(report, display)
    if EXCLUDED in report:
        excluded = report[EXCLUDED]
        text += (
            "\n\n---\n\n"
            + render_significance_md(
                excluded, display, level=1,
                heading=f"# Significance excluding scenario {excluded['scenario']} ({excluded['positives']} positives): "
                        "the insiders the control plane can observe",
            )
        )
    (run_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    print(
        f"[{stem}] {run_dir}: {report['events']:,} events, {report['positives']} positives, "
        f"{len(columns) - 1} rivals, {resamples} resamples in {report['seconds']:.0f}s"
        + (f"; +{EXCLUDED} ({report[EXCLUDED]['positives']} positives)" if EXCLUDED in report else ""),
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap CIs and DeLong tests of finished runs (no training).")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", type=Path, help="One output directory (contains mvp_metrics.json).")
    target.add_argument("--root", type=Path, help="A seed root: every <root>/seed<N>/ with test scores.")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42, help="Seed of the resampling (not of the runs).")
    parser.add_argument(
        "--exclude-scenario", type=int, default=None,
        help="Also tabulate without this scenario's positives (r6.2: 2 = CMP2946, blind in the control plane).",
    )
    parser.add_argument(
        "--reference-ml", action="store_true",
        help="Use pure learning layer RCAD-ML (1 - trust_session) as reference against pure-ML baselines (writes significance_ml.*).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker threads across methods (bit-for-bit identical to 1).")
    args = parser.parse_args()
    base = args.run if args.run is not None else args.root
    base = base if base.is_absolute() else ROOT / base
    runs = sorted(p for p in base.glob("seed*") if (p / "test_scores_t01.parquet").exists()) if args.root is not None else [base]
    if not runs:
        raise SystemExit(f"no run with test scores under {base}")
    for run_dir in runs:
        report_one(
            run_dir,
            resamples=args.resamples,
            seed=args.seed,
            exclude_scenario=args.exclude_scenario,
            reference_ml=args.reference_ml,
            workers=args.workers,
        )
    stem = "significance_ml" if args.reference_ml else "significance"
    print("\n" + (runs[0] / f"{stem}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
