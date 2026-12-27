"""Significance evidence for the paper's Table 4: user-level block bootstrap CIs and DeLong's test.

Both comparisons are *paired*: every method is scored on the same test events, so the resampled
unit is the user (an insider's events stay together), and the statistic of interest is usually the
difference between two methods on the same resample. Nothing here trains anything; the inputs are
the per-event labels and scores that `run_mvp` / the baseline runner persist next to their metrics
(`test_scores_<method>.parquet`, one row per test event).

The bootstrap is exact for every resample and cheap at full scale: each method's events are ranked
once, and drawing users with replacement only re-weights the already ranked rows, so a resample of
3.7M events costs a few cumulative sums per method instead of six fresh sorts.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from zt_engine.eval.metrics import DEFAULT_FPR_TARGETS
from zt_engine.models.base import insider_identity

METRICS: tuple[str, ...] = ("roc_auc", "pr_auc", *(f"recall_at_fpr_{t:g}" for t in DEFAULT_FPR_TARGETS))
# Key columns of a persisted score file: they identify the test events every method shares.
KEY_COLUMNS: tuple[str, ...] = ("subject_id", "insider", "scenario", "malicious", "insider_window", "timestamp")
_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")  # renamed in NumPy 2; trapz removed in 2.4


# --------------------------------------------------------------------------- persisted per-event test scores
def test_score_frame(test_df: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per test event, in test-row order: who, when, the answer-key labels, then one column per score."""
    frame = pd.DataFrame(
        {
            "subject_id": test_df["subject_id"].astype(str).to_numpy(),
            "insider": insider_identity(test_df),
            "scenario": test_df["eval_scenario_id"].to_numpy(dtype=np.int8),
            "malicious": test_df["eval_is_malicious_event"].to_numpy(dtype=bool),
            "insider_window": test_df["eval_is_insider_window"].to_numpy(dtype=bool),
            "timestamp": test_df["timestamp"].to_numpy(),
        }
    )
    for name, value in scores.items():
        frame[name] = np.asarray(value)
    return frame


def write_test_scores(path: str | Path, frame: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, compression="zstd", index=False)


def load_run_scores(run_dir: str | Path, columns: Mapping[str, tuple[str, str]]) -> pd.DataFrame:
    """One frame with every method's score, keyed by the test events all of them share.

    `columns` maps a method name to `(file under run_dir, score column)`. The key columns of every
    file must be identical: they are all written from the same test split in the same row order.
    """
    frames = {name: pd.read_parquet(Path(run_dir) / file) for name, (file, _) in columns.items()}
    first = next(iter(frames.values()))
    for name, frame in frames.items():
        if len(frame) != len(first) or not frame[list(KEY_COLUMNS)].equals(first[list(KEY_COLUMNS)]):
            raise ValueError(f"{name}: test events differ from {next(iter(frames))} (every method must share one test split)")
    out = first[list(KEY_COLUMNS)].copy()
    for name, (_, column) in columns.items():
        out[name] = frames[name][column].to_numpy(dtype=np.float64)
    return out


# --------------------------------------------------------------------------- point metrics
def recall_at_fpr(y_true: np.ndarray, score: np.ndarray, fpr: float) -> float:
    """Recall of the most permissive threshold whose false-positive rate stays at or below `fpr`.

    Same convention as `compute_low_fpr_metrics` (the oracle threshold on the scored data itself),
    in one sort: ties are flagged together, so the threshold is a score value, never a cut inside a tie.
    """
    y = np.asarray(y_true, dtype=bool)
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="mergesort")
    sorted_y = y[order]
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return float("nan")
    false_positives = np.cumsum(~sorted_y)
    true_positives = np.cumsum(sorted_y)
    sorted_score = np.asarray(score, dtype=np.float64)[order]
    last_of_tie = np.r_[sorted_score[1:] != sorted_score[:-1], True]  # only the last row of a tied block is a threshold
    allowed = last_of_tie & (false_positives <= fpr * negatives)
    return float(true_positives[allowed].max() / positives) if allowed.any() else 0.0


def point_metrics(y_true: np.ndarray, score: np.ndarray, metrics: tuple[str, ...] = METRICS) -> dict[str, float]:
    y, s = np.asarray(y_true, dtype=bool), np.asarray(score, dtype=np.float64)
    out: dict[str, float] = {}
    for name in metrics:
        if name == "roc_auc":
            out[name] = float(roc_auc_score(y, s))
        elif name == "pr_auc":
            out[name] = float(average_precision_score(y, s))
        elif name.startswith("recall_at_fpr_"):
            out[name] = recall_at_fpr(y, s, float(name.rsplit("_", 1)[1]))
        else:
            raise ValueError(f"unknown metric {name}")
    return out


# --------------------------------------------------------------------------- user-level block bootstrap
class _Ranked:
    """One method's events in descending score order with its tie blocks, scored under row weights.

    With integer weights (how often a resample drew each row's user) the weighted cumulative sums
    at the tie-block ends are the ROC / precision-recall curve of the resample, so every metric is
    the same function of the curve as at full weight: trapezoidal ROC area (sklearn's `roc_auc_score`
    convention, ties worth one half), the step-sum average precision of sklearn, and `recall_at_fpr`.
    """

    __slots__ = ("order", "pos", "neg", "ends")

    def __init__(self, y: np.ndarray, score: np.ndarray) -> None:
        self.order = np.argsort(-score, kind="mergesort")
        self.pos = y[self.order].astype(np.float64)
        self.neg = 1.0 - self.pos
        sorted_score = score[self.order]
        self.ends = np.flatnonzero(np.r_[sorted_score[1:] != sorted_score[:-1], True])

    def metrics(self, weight: np.ndarray, fpr_targets: tuple[float, ...]) -> dict[str, float]:
        weighted = weight[self.order]
        pos_cum = np.cumsum(weighted * self.pos)[self.ends]
        neg_cum = np.cumsum(weighted * self.neg)[self.ends]
        m, n = pos_cum[-1], neg_cum[-1]
        if not m or not n:
            return {name: float("nan") for name in ("roc_auc", "pr_auc", *(f"recall_at_fpr_{t:g}" for t in fpr_targets))}
        recall = pos_cum / m
        # Precision of a tie block nobody was drawn into is left at 0: its recall increment is 0 too,
        # so it contributes nothing (sklearn never sees empty thresholds).
        mass = pos_cum + neg_cum
        precision = np.divide(pos_cum, mass, out=np.zeros_like(pos_cum), where=mass > 0)
        out = {
            "roc_auc": float(_TRAPEZOID(np.r_[0.0, recall], np.r_[0.0, neg_cum / n])),
            "pr_auc": float(np.sum(np.diff(np.r_[0.0, recall]) * precision)),
        }
        for target in fpr_targets:
            allowed = neg_cum <= target * n
            out[f"recall_at_fpr_{target:g}"] = float(pos_cum[allowed].max() / m) if allowed.any() else 0.0
        return out


def _user_codes(users: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    codes, labels = pd.factorize(pd.Series(users).astype(str))
    return codes.astype(np.int64), labels


def paired_user_bootstrap(
    y_true: np.ndarray,
    users: np.ndarray,
    scores: dict[str, np.ndarray],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    metrics: tuple[str, ...] = METRICS,
    reference: str | None = None,
    workers: int = 1,
) -> dict[str, dict[str, dict[str, float]]]:
    """Percentile 95% CIs of every metric for every method, and of each method's gap to `reference`.

    Each resample draws users with replacement (their event blocks whole, repeated users repeated),
    so within-user dependence and the per-user event counts are preserved. The gap is computed on the
    same resample for both methods (paired). `p_gap` is the two-sided sign share of the gap with the
    add-one correction; a tie (gap exactly 0) counts on both sides, so a gap that is 0 in most
    resamples is no evidence of a difference - which agrees with the percentile interval of the gap.
    """
    y = np.asarray(y_true, dtype=bool)
    names = list(scores)
    assert len(y) == len(np.asarray(users)) and all(len(scores[n]) == len(y) for n in names)
    fpr_targets = tuple(float(name.rsplit("_", 1)[1]) for name in metrics if name.startswith("recall_at_fpr_"))
    ranked = {name: _Ranked(y, np.asarray(scores[name], dtype=np.float64)) for name in names}
    codes, labels = _user_codes(np.asarray(users))
    n_users = len(labels)
    rng = np.random.RandomState(seed)
    draws = {name: {m: np.empty(n_resamples) for m in metrics} for name in names}
    if workers > 1 and len(names) > 1 and n_users > 0:
        # Pre-draw identical user multiplicities so parallel workers match `workers=1` bit-for-bit.
        mults = np.empty((n_resamples, n_users), dtype=np.uint16)
        for b in range(n_resamples):
            mults[b] = np.bincount(rng.randint(0, n_users, size=n_users), minlength=n_users)

        def _eval_one(name: str) -> tuple[str, dict[str, np.ndarray]]:
            r = ranked[name]
            local = {m: np.empty(n_resamples) for m in metrics}
            for b in range(n_resamples):
                w = mults[b][codes].astype(np.float64)
                vals = r.metrics(w, fpr_targets)
                for m in metrics:
                    local[m][b] = vals[m]
            return name, local

        with ThreadPoolExecutor(max_workers=min(workers, len(names))) as pool:
            for name, local in pool.map(_eval_one, names):
                draws[name] = local
    else:
        for b in range(n_resamples):
            multiplicity = np.bincount(rng.randint(0, n_users, size=n_users), minlength=n_users).astype(np.float64)
            weight = multiplicity[codes]
            for name in names:
                values = ranked[name].metrics(weight, fpr_targets) if n_users else {m: float("nan") for m in metrics}
                for m in metrics:
                    draws[name][m][b] = values[m]
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name in names:
        out[name] = {}
        for m in metrics:
            sample = draws[name][m]
            finite = sample[np.isfinite(sample)]
            low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (float("nan"), float("nan"))
            out[name][m] = {"ci_low": float(low), "ci_high": float(high), "resamples": int(len(finite))}
            if reference is not None and reference in names and reference != name:
                gap = sample - draws[reference][m]
                finite_gap = gap[np.isfinite(gap)]
                if len(finite_gap):
                    # Ties on both sides: counted on one side only, a gap that is 0 in 999 of 1,000 resamples
                    # and negative once would read as "below zero in every resample" and get p = 0.002.
                    at_or_below = int((finite_gap <= 0).sum())
                    at_or_above = int((finite_gap >= 0).sum())
                    out[name][m].update(
                        {
                            "gap_ci_low": float(np.percentile(finite_gap, 2.5)),
                            "gap_ci_high": float(np.percentile(finite_gap, 97.5)),
                            "p_gap": float(min(1.0, 2.0 * (min(at_or_below, at_or_above) + 1.0) / (len(finite_gap) + 1.0))),
                            "gap_ties": int((finite_gap == 0).sum()),
                        }
                    )
    return out


def holm_bonferroni(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm's step-down adjusted p-values of one family of tests (valid under any dependence).

    Undefined inputs stay undefined and do not count towards the size of the family.
    """
    finite = sorted(((key, float(p)) for key, p in pvalues.items() if p is not None and np.isfinite(p)), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(finite):
        running = max(running, (len(finite) - rank) * p)
        adjusted[key] = min(1.0, running)
    return {key: adjusted.get(key, float("nan")) for key in pvalues}


# --------------------------------------------------------------------------- DeLong (paired ROC curves)
def _midrank(x: np.ndarray) -> np.ndarray:
    """Midranks of `x` (ties share the average rank), in the order of `x`."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = len(x)
    starts = np.flatnonzero(np.r_[True, sorted_x[1:] != sorted_x[:-1]])  # first position of every tie block
    ends = np.r_[starts[1:], n] - 1  # ... and its last
    block = np.cumsum(np.r_[True, sorted_x[1:] != sorted_x[:-1]]) - 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = 0.5 * (starts[block] + ends[block]) + 1.0
    return ranks


def delong_roc_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict[str, float]:
    """DeLong's test of two paired ROC curves (Sun & Xu 2014 fast algorithm, exact tie handling).

    Returns both AUCs, their standard errors, the difference, `z` and the two-sided `p`. Identical
    scores give an empty difference and `p = 1`.
    """
    y = np.asarray(y_true, dtype=bool)
    a, b = (np.asarray(s, dtype=np.float64) for s in (score_a, score_b))
    m, n = int(y.sum()), int((~y).sum())
    if not m or not n:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "se_a": float("nan"), "se_b": float("nan"), "diff": float("nan"), "z": float("nan"), "p": float("nan")}
    pos_rows = np.flatnonzero(y)
    neg_rows = np.flatnonzero(~y)
    preds = np.vstack([a, b])
    positives, negatives = preds[:, pos_rows], preds[:, neg_rows]
    k = len(preds)
    tx = np.vstack([_midrank(positives[r]) for r in range(k)])
    ty = np.vstack([_midrank(negatives[r]) for r in range(k)])
    tz = np.vstack([_midrank(np.concatenate([positives[r], negatives[r]])) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n  # structural components of each AUC
    v10 = 1.0 - (tz[:, m:] - ty) / m
    covariance = np.cov(v01) / m + np.cov(v10) / n
    variance = float(covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1])
    difference = float(aucs[0] - aucs[1])
    z = difference / math.sqrt(variance) if variance > 0 else float("nan")
    p = float(math.erfc(abs(z) / math.sqrt(2.0))) if math.isfinite(z) else 1.0
    return {
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "se_a": float(math.sqrt(covariance[0, 0])), "se_b": float(math.sqrt(covariance[1, 1])),
        "diff": difference, "z": float(z), "p": p,
    }


# --------------------------------------------------------------------------- one run, every method
def significance_report(
    scores: pd.DataFrame, *, reference: str, n_resamples: int = 1000, seed: int = 42, metrics: tuple[str, ...] = METRICS, workers: int = 1
) -> dict[str, Any]:
    """Point values, user-level bootstrap CIs, paired gaps to `reference` and DeLong tests against it.

    `scores` is a frame of `load_run_scores`: the key columns plus one float column per method. The
    resampling unit is the answer-key owner (`insider`): an event recorded under a borrowed account
    stays in the block of the insider who borrowed it. Two Holm families: every `p_gap` of this
    table together, and the DeLong tests (ROC AUC only) together.
    """
    y = scores["malicious"].to_numpy(dtype=bool)
    users = scores["insider"].to_numpy()
    methods = [c for c in scores.columns if c not in KEY_COLUMNS]
    if reference not in methods:
        raise ValueError(f"reference {reference!r} is not a scored method of this frame")
    vectors = {m: scores[m].to_numpy(dtype=np.float64) for m in methods}
    bootstrap = paired_user_bootstrap(y, users, vectors, n_resamples=n_resamples, seed=seed, metrics=metrics, reference=reference, workers=workers)
    delong = {m: delong_roc_test(y, vectors[reference], vectors[m]) for m in methods if m != reference}
    p_gap = {f"{m}|{metric}": bootstrap[m][metric]["p_gap"] for m in methods if m != reference for metric in metrics if "p_gap" in bootstrap[m][metric]}
    return {
        "events": int(len(y)),
        "positives": int(y.sum()),
        "users": int(pd.Series(users).nunique()),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "reference": reference,
        "point": {m: point_metrics(y, vectors[m], metrics) for m in methods},
        "bootstrap": bootstrap,
        "delong_roc": delong,
        "holm": {
            "p_gap": holm_bonferroni(p_gap),  # keys "<method>|<metric>"
            "delong": holm_bonferroni({m: test["p"] for m, test in delong.items()}),
        },
    }


def _p_value(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.3f}" if p >= 1e-3 else f"{p:.1e}"


def _marked(p: float, adjusted: float) -> str:
    """`p` as text, followed by the Holm-adjusted value; a star when it stays below 5% after adjustment."""
    if not np.isfinite(adjusted):
        return _p_value(p)
    return f"{_p_value(p)} / {_p_value(adjusted)}{' ★' if adjusted < 0.05 else ''}"


def render_significance_md(
    report: dict[str, Any], display: Mapping[str, str] | None = None, *, heading: str | None = None, level: int = 2
) -> str:
    """The significance report as GitHub-flavored markdown: one table per metric, one row per method.

    `p_gap` and `p_DeLong` are shown as `raw / Holm-adjusted`; DeLong's test is defined for the ROC
    curves, so its column stands in the ROC table only.
    """
    reference = report["reference"]
    methods = list(report["point"])
    shown = {m: (display or {}).get(m, m) for m in methods}
    hashes, sub = "#" * level, "#" * (level + 1)
    lines = [
        heading or f"{hashes} Significance: user-level paired bootstrap ({report['n_resamples']:,} resamples) and DeLong's test",
        "",
        f"Reference: **{shown[reference]}**. {report['events']:,} test events, {report['positives']:,} answer-keyed "
        f"positives, {report['users']:,} users; resampling seed {report['seed']}.",
        "",
        "CI = percentile 95% interval over user-level resamples (a user's events are drawn as one block). "
        "Gap = method - reference on the same resample; `p_gap` = two-sided sign share of the gap, a tie counting on "
        "both sides; `p_DeLong` = two-sided DeLong test of the paired ROC curves (events as units). Each is shown as "
        "`raw / Holm-adjusted` over all the tests of its kind in this table (★ = still below 5% after adjustment). "
        "With very few insiders in the test period the user-level interval mostly reflects which of them a resample draws.",
        "",
    ]
    for metric in report["point"][reference]:
        share = metric.startswith("recall_at_fpr_")
        fmt = (lambda v: f"{100 * v:.2f}%") if share else (lambda v: f"{v:.4f}")
        roc = metric == "roc_auc"
        lines += [
            f"{sub} {metric}" + (" (share of positives)" if share else ""),
            "",
            "| Method | point | 95% CI | gap vs reference [95% CI] | p_gap raw / Holm |" + (" p_DeLong raw / Holm |" if roc else ""),
            "| --- | --- | --- | --- | --- |" + (" --- |" if roc else ""),
        ]
        for m in methods:
            ci = report["bootstrap"][m][metric]
            if m == reference:
                gap, p_gap = "reference", ""
            else:
                span = f"{ci['gap_ci_low']:+.4f} … {ci['gap_ci_high']:+.4f}" if not share else f"{100 * ci['gap_ci_low']:+.2f} … {100 * ci['gap_ci_high']:+.2f} pp"
                gap, p_gap = span, _marked(ci.get("p_gap", float("nan")), report.get("holm", {}).get("p_gap", {}).get(f"{m}|{metric}", float("nan")))
            delong = report["delong_roc"].get(m)
            lines.append(
                f"| {shown[m]} | {fmt(report['point'][m][metric])} | {fmt(ci['ci_low'])} … {fmt(ci['ci_high'])} | {gap} | {p_gap} |"
                + (f" {_marked(delong['p'], report.get('holm', {}).get('delong', {}).get(m, float('nan')))} |" if roc and delong else "")
            )
        lines.append("")
    return "\n".join(lines)


def format_mean_std(values: list[float], *, percent: bool = False, digits: int = 2) -> str:
    """`mean +/- sample std` over seeds (population std with one seed: `std = 0`)."""
    array = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if not len(array):
        return "n/a"
    mean, std = float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0
    scale = 100.0 if percent else 1.0
    return f"{scale * mean:.{digits}f} +/- {scale * std:.{digits}f}"


__all__ = [
    "KEY_COLUMNS", "METRICS", "delong_roc_test", "format_mean_std", "holm_bonferroni", "load_run_scores", "paired_user_bootstrap",
    "point_metrics", "recall_at_fpr", "render_significance_md", "significance_report", "test_score_frame", "write_test_scores",
]
