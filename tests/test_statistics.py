"""Contracts of the significance toolkit: the fast recall-at-FPR is the pipeline's own convention,
DeLong's test reproduces sklearn's AUCs and the textbook behaviour, and the bootstrap resamples
whole users."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zt_engine.eval.metrics import DEFAULT_FPR_TARGETS, compute_low_fpr_metrics  # noqa: E402
from zt_engine.eval.statistics import (  # noqa: E402
    KEY_COLUMNS,
    _Ranked,
    delong_roc_test,
    format_mean_std,
    paired_user_bootstrap,
    point_metrics,
    recall_at_fpr,
)


def _population(seed: int = 0, users: int = 60, positives: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Labels, user ids, a strong score and a weak score, with heavy ties in the scores."""
    rng = np.random.RandomState(seed)
    y = np.zeros(6000, dtype=bool)
    y[rng.choice(6000, size=positives, replace=False)] = True
    users = np.array([f"u{rng.randint(0, users):02d}" for _ in range(6000)])
    strong = np.round((0.45 * y + 0.55 * rng.rand(6000)) * 10) / 10  # overlaps the negatives: AUC ~0.8, not a perfect ranker
    weak = np.round((0.3 * y + 0.7 * rng.rand(6000)) * 10) / 10
    return y, users, strong, weak, rng.permutation(6000)


def test_fast_recall_at_fpr_is_the_pipeline_convention_including_ties() -> None:
    y, _, strong, weak, _ = _population()
    for score in (strong, weak):
        reference = compute_low_fpr_metrics(y, score)
        for target in DEFAULT_FPR_TARGETS:
            assert recall_at_fpr(y, score, target) == reference[f"recall_at_fpr_{target:g}"]
    assert recall_at_fpr(np.array([True]), np.array([0.5]), 0.01) != recall_at_fpr(np.array([True]), np.array([0.5]), 0.01)  # one class: NaN
    assert recall_at_fpr(y, weak, 0.0) >= 0.0  # defined at a zero budget (no false positive allowed)


def test_point_metrics_match_sklearn() -> None:
    y, _, strong, _, _ = _population()
    metrics = point_metrics(y, strong)
    assert metrics["roc_auc"] == roc_auc_score(y, strong)
    assert set(metrics) == {"roc_auc", "pr_auc", *(f"recall_at_fpr_{t:g}" for t in DEFAULT_FPR_TARGETS)}
    with pytest.raises(ValueError):
        point_metrics(y, strong, ("accuracy",))


def test_delong_test_reproduces_aucs_and_the_textbook_behaviour() -> None:
    y, _, strong, weak, _ = _population(seed=1)
    result = delong_roc_test(y, strong, weak)
    assert result["auc_a"] == pytest.approx(roc_auc_score(y, strong), abs=1e-12)
    assert result["auc_b"] == pytest.approx(roc_auc_score(y, weak), abs=1e-12)
    assert result["diff"] == pytest.approx(result["auc_a"] - result["auc_b"], abs=1e-12) and result["diff"] > 0
    assert result["p"] < 0.01 and 0 < result["se_a"] < 0.1
    same = delong_roc_test(y, strong, strong)
    assert same["diff"] == 0.0 and same["p"] == 1.0 and np.isnan(same["z"])
    flipped = delong_roc_test(y, weak, strong)
    assert flipped["diff"] == pytest.approx(-result["diff"]) and flipped["p"] == pytest.approx(result["p"])
    empty = delong_roc_test(np.zeros(10, dtype=bool), np.linspace(0, 1, 10), np.linspace(1, 0, 10))
    assert np.isnan(empty["auc_a"]) and empty["p"] != empty["p"]  # one class: nothing to test


def test_user_block_bootstrap_is_paired_and_resamples_whole_users() -> None:
    y, users, strong, weak, permutation = _population(seed=2, users=40)
    y, users, strong, weak = y[permutation], users[permutation], strong[permutation], weak[permutation]  # rows not grouped by user
    point = point_metrics(y, strong)
    result = paired_user_bootstrap(y, users, {"ours": strong, "rival": weak}, n_resamples=200, seed=7, reference="ours")
    for metric, value in point.items():
        ci = result["ours"][metric]
        assert ci["ci_low"] <= value <= ci["ci_high"] and ci["resamples"] == 200, metric
    assert "p_gap" not in result["ours"]["pr_auc"]  # the reference has no gap against itself
    gap = result["rival"]["pr_auc"]
    assert gap["gap_ci_high"] < 0 and gap["p_gap"] < 0.01  # the weaker score is significantly weaker, paired
    # Deterministic in the seed; a one-user frame still yields finite, degenerate intervals.
    again = paired_user_bootstrap(y, users, {"ours": strong, "rival": weak}, n_resamples=200, seed=7, reference="ours")
    assert again == result
    single = paired_user_bootstrap(y[:50], np.array(["only"] * 50), {"a": strong[:50], "b": weak[:50]}, n_resamples=20, reference="a")
    assert single["b"]["roc_auc"]["ci_low"] == single["b"]["roc_auc"]["ci_high"]
    with pytest.raises(AssertionError):
        paired_user_bootstrap(y, users, {"short": strong[:-1]})


def test_weighted_resample_metrics_equal_the_metrics_of_the_replicated_rows() -> None:
    """The bootstrap re-weights ranked rows instead of rebuilding a frame: both must agree exactly,
    including when whole users (and with them whole tie blocks) are absent from a resample."""
    y, users, strong, _, _ = _population(seed=3, users=25)  # scores rounded to 0.1: wide tie blocks
    targets = (0.001, 0.005, 0.01, 0.05)
    ranked = _Ranked(y, strong)
    rng = np.random.RandomState(5)
    labels = sorted(set(users))
    for _ in range(5):
        multiplicity = rng.randint(0, 4, size=len(labels))  # 0 = the user is not drawn
        weight = multiplicity[np.array([labels.index(u) for u in users])]
        rows = np.repeat(np.arange(len(y)), weight)
        expected = {
            "roc_auc": roc_auc_score(y[rows], strong[rows]),
            "pr_auc": average_precision_score(y[rows], strong[rows]),
            **{f"recall_at_fpr_{t:g}": recall_at_fpr(y[rows], strong[rows], t) for t in targets},
        }
        assert ranked.metrics(weight, targets) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_persisted_scores_are_keyed_by_the_shared_test_events(tmp_path) -> None:
    """`run_mvp` and the baseline runner each write one file per method; they are joined on the key
    columns, and a method scored on different events is refused instead of silently mis-paired."""
    import pandas as pd

    from zt_engine.eval.statistics import load_run_scores, test_score_frame, write_test_scores

    test_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2011-01-02", "2011-01-03", "2011-01-04", "2011-01-05"]),
            "subject_id": ["u1", "u2", "u1", "u3"],
            "eval_insider_id": ["u2", "", "", ""],  # an impersonated event: credited to the insider
            "eval_scenario_id": [2, 0, 0, 0],
            "eval_is_malicious_event": [True, False, False, False],
            "eval_is_insider_window": [False, False, True, False],
        }
    )
    frame = test_score_frame(test_df, {"risk": [0.9, 0.1, 0.2, 0.3]})
    assert frame["insider"].tolist() == ["u2", "u2", "u1", "u3"] and frame["malicious"].tolist() == [True, False, False, False]
    assert frame["scenario"].tolist() == [2, 0, 0, 0] and frame["risk"].tolist() == [0.9, 0.1, 0.2, 0.3]
    write_test_scores(tmp_path / "ours.parquet", frame)
    write_test_scores(tmp_path / "theirs.parquet", frame.assign(score=[0.8, 0.4, 0.2, 0.1]))
    joined = load_run_scores(tmp_path, {"ours": ("ours.parquet", "risk"), "theirs": ("theirs.parquet", "score")})
    assert joined["ours"].tolist() == [0.9, 0.1, 0.2, 0.3] and joined["theirs"].tolist() == [0.8, 0.4, 0.2, 0.1]
    # Same events in another row order: not the same test set for a paired comparison.
    write_test_scores(tmp_path / "shifted.parquet", test_score_frame(test_df.iloc[[1, 0, 2, 3]], {"score": [0.4, 0.8, 0.2, 0.1]}))
    with pytest.raises(ValueError, match="test events differ"):
        load_run_scores(tmp_path, {"ours": ("ours.parquet", "risk"), "shifted": ("shifted.parquet", "score")})


def test_mean_std_formatting() -> None:
    assert format_mean_std([0.5, 0.7]) == "0.60 +/- 0.14"  # sample std (ddof = 1)
    assert format_mean_std([0.5, 0.7], percent=True) == "60.00 +/- 14.14"
    assert format_mean_std([0.25]) == "0.25 +/- 0.00"
    assert format_mean_std([None, float("nan")]) == "n/a"


def test_significance_script_reads_a_run_directory(tmp_path) -> None:
    """End to end on synthetic score files: the script finds every method under a run directory,
    compares each with T01 on the shared test events and writes json + markdown."""
    import importlib.util
    import json

    from zt_engine.eval.statistics import test_score_frame, write_test_scores

    spec = importlib.util.spec_from_file_location("significance_cert", ROOT / "scripts" / "significance_cert.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    y, users, strong, weak, _ = _population(seed=4, users=30)
    scenario = np.where(y, np.where(np.cumsum(y) % 2, 2, 1), 0)  # the positives split over two scenarios
    test_df = pd.DataFrame(
        {"timestamp": pd.to_datetime("2011-01-01") + pd.to_timedelta(np.arange(len(y)), unit="min"), "subject_id": users,
         "eval_insider_id": ["" if not hit else "insider" for hit in y], "eval_scenario_id": scenario,
         "eval_is_malicious_event": y, "eval_is_insider_window": False}
    )
    write_test_scores(tmp_path / "test_scores_t01.parquet", test_score_frame(test_df, {"risk_rank": strong, "m1_identity": np.ones(len(y))}))
    write_test_scores(tmp_path / "test_scores_gids_lite.parquet", test_score_frame(test_df, {"score": weak}))
    columns = module.score_columns(tmp_path)
    assert columns == {"t01": ("test_scores_t01.parquet", "risk_rank"), "gids_lite": ("test_scores_gids_lite.parquet", "score")}
    report = module.report_one(tmp_path, resamples=40, seed=1, exclude_scenario=2)
    saved = json.loads((tmp_path / "significance.json").read_text(encoding="utf-8"))
    assert saved["positives"] == int(y.sum()) and set(saved["delong_roc"]) == {"gids_lite"}
    assert saved["delong_roc"]["gids_lite"]["p"] < 0.01  # the strong score separates what the weak one does not
    metrics = list(saved["point"]["t01"])
    # Two Holm families: every p_gap of the table together, the DeLong tests (ROC AUC only) together; raw and adjusted both on record.
    assert set(saved["holm"]["p_gap"]) == {f"gids_lite|{metric}" for metric in metrics} and set(saved["holm"]["delong"]) == {"gids_lite"}
    assert saved["holm"]["delong"]["gids_lite"] == saved["delong_roc"]["gids_lite"]["p"]  # one test in its family: unchanged
    for metric in metrics:
        assert saved["holm"]["p_gap"][f"gids_lite|{metric}"] >= saved["bootstrap"]["gids_lite"][metric]["p_gap"]
    # The second block, from the same persisted scores: the insiders of scenario 2 left out.
    excluded = saved[module.EXCLUDED]
    assert excluded["positives"] == int(((scenario == 1) & y).sum()) and excluded["scenario"] == 2
    assert excluded["events"] == int((scenario != 2).sum()) and set(excluded["holm"]) == {"p_gap", "delong"}
    text = (tmp_path / "significance.md").read_text(encoding="utf-8")
    assert "T01 (ours)" in text and "GIDS-Lite (ACM CCS'26)" in text and "## recall_at_fpr_0.001" in text
    assert text.count("p_DeLong raw / Holm") == 2  # the ROC table of each block, and nothing else: DeLong is defined for ROC curves only
    assert "### roc_auc" in text and "\n## roc_auc\n" in text  # the excluded block hangs one level higher
    assert text.count(f"# Significance excluding scenario 2 ({excluded['positives']} positives)") == 1
    # A scenario without positives adds nothing.
    plain = module.report_one(tmp_path, resamples=40, seed=1, exclude_scenario=5)
    assert module.EXCLUDED not in plain and (tmp_path / "significance.md").read_text(encoding="utf-8").count("p_DeLong raw / Holm") == 1
    assert "positivitives" not in text
    (tmp_path / "test_scores_t01.parquet").unlink()
    with pytest.raises(SystemExit):
        module.score_columns(tmp_path)


def test_holm_bonferroni_adjusts_each_family_step_down() -> None:
    from zt_engine.eval.statistics import holm_bonferroni

    assert holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    assert holm_bonferroni({"x": 0.2, "y": 0.6}) == {"x": 0.4, "y": 0.6}
    assert holm_bonferroni({"a": 0.5, "b": 0.7}) == {"a": 1.0, "b": 1.0}  # capped, and never smaller than a larger raw p
    assert holm_bonferroni({"only": 0.9}) == {"only": 0.9} and holm_bonferroni({}) == {}
    partial = holm_bonferroni({"gone": float("nan"), "kept": 0.01, "none": None})  # undefined tests do not enlarge the family
    assert partial["kept"] == 0.01 and np.isnan(partial["gone"]) and np.isnan(partial["none"])


def test_a_tied_gap_is_no_evidence_of_a_difference() -> None:
    """The sign share with ties on one side only read 999 ties and one negative gap as p = 0.002;
    a tie counts on both sides now, so it is p = 1 - as the interval of the gap says."""
    users = np.repeat([f"u{i:02d}" for i in range(20)], 51)
    y = np.tile(np.r_[True, np.zeros(50, dtype=bool)], 20)
    perfect = y.astype(float)
    same = paired_user_bootstrap(y, users, {"ours": perfect, "rival": perfect.copy()}, n_resamples=300, seed=3, reference="ours", metrics=("roc_auc",))
    gap = same["rival"]["roc_auc"]
    assert gap["gap_ties"] == 300 and gap["p_gap"] == 1.0 and gap["gap_ci_low"] == gap["gap_ci_high"] == 0.0
    # The rival misses the positive of one user: below reference in every resample that draws her, tied otherwise.
    weaker = perfect.copy()
    weaker[0] = 0.0
    mixed = paired_user_bootstrap(y, users, {"ours": perfect, "rival": weaker}, n_resamples=300, seed=3, reference="ours", metrics=("roc_auc",))
    gap = mixed["rival"]["roc_auc"]
    assert gap["gap_ties"] > 0 and gap["gap_ci_low"] <= 0.0 <= gap["gap_ci_high"]
    assert gap["p_gap"] == pytest.approx(min(1.0, 2.0 * (gap["gap_ties"] + 1.0) / (gap["resamples"] + 1.0)))
    assert gap["p_gap"] > 0.05  # a difference that vanishes in a third of the resamples is not significant


def test_report_resamples_insiders_not_accounts() -> None:
    """The bootstrap block is the answer-key owner: an insider's events recorded under a borrowed
    account stay in the insider's block."""
    from unittest.mock import patch

    from zt_engine.eval import statistics
    from zt_engine.eval.statistics import significance_report, test_score_frame

    test_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime("2011-01-01") + pd.to_timedelta(np.arange(400), unit="min"),
            "subject_id": ["acctA"] * 100 + ["acctB"] * 100 + [f"u{i:02d}" for i in range(200)],
            "eval_insider_id": ["ins"] * 200 + [""] * 200,  # one insider, two accounts
            "eval_scenario_id": np.r_[np.ones(200, dtype=int), np.zeros(200, dtype=int)],
            "eval_is_malicious_event": np.r_[np.arange(200) % 10 == 0, np.zeros(200, dtype=bool)],
            "eval_is_insider_window": False,
        }
    )
    rng = np.random.RandomState(0)
    scores = test_score_frame(test_df, {"ours": rng.rand(400), "rival": rng.rand(400)})
    assert scores["insider"].nunique() == 201  # the insider once, although two accounts recorded her events
    original, seen = statistics.paired_user_bootstrap, {}

    def spy(y, users, *args, **kwargs):
        seen["users"] = np.asarray(users).copy()
        return original(y, users, *args, **kwargs)

    with patch.object(statistics, "paired_user_bootstrap", spy):
        report = significance_report(scores, reference="ours", n_resamples=10)
    assert pd.Series(seen["users"]).nunique() == 201 and "ins" in set(pd.Series(seen["users"]))
    assert report["users"] == 201 and set(report["holm"]) == {"p_gap", "delong"}


def test_trapezoid_fallback_and_r62_baseline_markdown_header() -> None:
    """NumPy 2.4+ drops `np.trapz` (no eager lookup); baseline markdown header follows `meta` dataset/split."""
    from zt_engine.eval import statistics
    from zt_engine.eval.baselines import render_baseline_comparison_md

    assert callable(statistics._TRAPEZOID)
    assert float(statistics._TRAPEZOID(np.array([0.0, 1.0]), np.array([0.0, 1.0]))) == pytest.approx(0.5)

    dummy_row = {
        "display_name": "T01 V2.0 (Ours)",
        "test": {
            "roc_auc": 0.99, "pr_auc": 0.54,
            "recall_at_fpr_0.001": 0.64, "recall_at_fpr_0.005": 0.91,
            "recall_at_fpr_0.01": 0.92, "recall_at_fpr_0.05": 0.98,
            "blocked_at_operating_point": {"recall": 0.48, "fpr": 0.0092},
        },
        "test_seen_users": None,
        "test_unseen_users_cold_start": None,
        "test_false_block_rates": None,
        "per_scenario": None,
        "pre_exfiltration_lead_time": None,
        "batch_amortized_ms_per_event": 0.067,
    }
    md = render_baseline_comparison_md(
        {"t01_full": dummy_row},
        meta={
            "dataset_tag": "6.2",
            "split": {"train": ["2010-01-01", "2010-05-31"], "val": ["2010-06-01", "2010-07-31"], "test": ["2010-08-01", "2011-05-31"]},
            "target_val_fpr": 0.01,
            "total_events": 7096976, "test_events": 4065121, "test_positives": 161, "unseen_users": 400, "device": "cuda",
        },
    )
    assert "CERT r6.2 Benchmark" in md
    assert "Train 2010-01-01..2010-05-31 / Val 2010-06-01..2010-07-31 / Test 2010-08-01..2011-05-31" in md
    assert "CERT r5.2" not in md
