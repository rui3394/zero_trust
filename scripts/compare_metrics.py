"""Compare two `mvp_metrics.json` files key by key and report every value that differs.

    python scripts/compare_metrics.py outputs/_memcheck/before/mvp_metrics.json outputs/_memcheck/after/mvp_metrics.json

Used as the equivalence gate of a refactor: a memory or speed change to the engine must leave every
metric bit-identical, so timing, memory and progress-log entries are the only keys ignored.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Wall-clock / machine dependent entries: they may differ, everything else may not.
VOLATILE_KEYS = frozenset({
    "fit_seconds", "total_runtime_seconds", "peak_memory_mb", "memory_timeline", "torch_threads",
    "batch_scoring_seconds", "batch_scoring_events", "batch_amortized_cert_ms_per_event",
    "batch_amortized_spedia_ms_per_event", "single_request_mean_ms", "single_request_p50_ms",
    "single_request_p95_ms", "single_request_max_ms", "single_request_cpu_mean_ms", "single_request_cpu_p95_ms",
    "m3_train_log", "generated_at", "elapsed_seconds",
})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def diff(
    before: Any, after: Any, path: str = "", out: list[tuple[str, Any, Any]] | None = None, ignore: frozenset[str] = frozenset()
) -> list[tuple[str, Any, Any]]:
    out = [] if out is None else out
    name = path.rsplit(".", 1)[-1]
    if name in VOLATILE_KEYS or path.lstrip(".") in ignore:  # ignore: whole top-level sections
        return out
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(set(before) | set(after), key=str):
            if key not in before or key not in after:
                out.append((f"{path}.{key}", before.get(key, "<absent>"), after.get(key, "<absent>")))
            else:
                diff(before[key], after[key], f"{path}.{key}", out, ignore)
    elif _is_number(before) and _is_number(after):
        same = (before == after) or (math.isnan(before) and math.isnan(after))  # NaN keys are compared by identity
        if not same:
            out.append((path, before, after))
    elif isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        for i, (b, a) in enumerate(zip(before, after)):
            diff(b, a, f"{path}[{i}]", out)
    elif before != after:
        out.append((path, before, after))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Key-by-key comparison of two mvp_metrics.json files.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--tolerance", type=float, default=0.0,
        help="Report a differing number only when |before - after| exceeds this (M3 training is not bit-reproducible "
             "across runs; with --tolerance 0 the comparison is exact and is the gate for a frozen-checkpoint re-scoring).",
    )
    parser.add_argument(
        "--count-tolerance", type=int, default=0,
        help="Same for integer leaves (event / user counts): a GPU re-scoring may flip a handful of borderline events.",
    )
    parser.add_argument(
        "--allow-new-keys", action="store_true",
        help="Keys only present in `after` are listed as additions, not as failures (a sealed run predates them).",
    )
    parser.add_argument(
        "--ignore", action="append", default=[], metavar="KEY",
        help="Top-level section left out of the comparison (e.g. ablation_b_purge_train_malicious, which a "
             "re-scoring run does not do).",
    )
    args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    everything = diff(before, after, ignore=frozenset(args.ignore))
    additions = [
        item for item in everything
        if item[1] == "<absent>" and item[2] != "<absent>" and item[0].rsplit(".", 1)[-1] not in VOLATILE_KEYS
    ] if args.allow_new_keys else []
    added_paths = [path for path, _, _ in additions]
    differences = [
        (path, b, a) for path, b, a in everything
        if path.rsplit(".", 1)[-1] not in VOLATILE_KEYS  # e.g. a memory_timeline the sealed run never wrote
        and not any(path == added or path.startswith(added + ".") or path.startswith(added + "[") for added in added_paths)
        and not within(b, a, args.tolerance, args.count_tolerance)
    ]
    compared = 0

    def count(value: Any, path: str = "") -> None:
        nonlocal compared
        if path.rsplit(".", 1)[-1] in VOLATILE_KEYS or path.lstrip(".") in args.ignore:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                count(item, f"{path}.{key}")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                count(item, f"{path}[{i}]")
        else:
            compared += 1

    count(before)
    print(f"{args.before}  vs  {args.after}")
    print(
        f"compared {compared:,} metric leaves; {len(differences)} differ beyond tolerance {args.tolerance:g} "
        f"(counts {args.count_tolerance}); {len(additions)} leaves only in the second file"
    )
    for path, _, a in additions[:40]:
        print(f"  + {path}: {a!r}")
    for path, b, a in differences[:80]:
        print(f"  {path}: {b!r}  ->  {a!r}")
    return 1 if differences else 0


def within(before: Any, after: Any, tolerance: float, count_tolerance: int) -> bool:
    if _is_number(before) and _is_number(after):
        if isinstance(before, int) and isinstance(after, int):
            return abs(before - after) <= count_tolerance
        return abs(before - after) <= tolerance or (math.isnan(before) and math.isnan(after))
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return all(within(b, a, tolerance, count_tolerance) for b, a in zip(before, after))
    return before == after


if __name__ == "__main__":
    sys.exit(main())
