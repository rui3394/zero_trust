"""Contracts of the multi-seed driver: one isolated process per seed, private directories, resume,
reuse of a sealed run, and the per-seed insider bookkeeping the r6.2 cold-start numbers need."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from test_pipeline_smoke import build_corpus  # noqa: E402


def _driver():
    spec = importlib.util.spec_from_file_location("run_seeds_cert", ROOT / "scripts" / "run_seeds_cert.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(command: str, base: Path, root: Path, seeds: str = "7", **extra) -> SimpleNamespace:
    values = {"command": command, "config": base / "config.yaml", "root": root, "seeds": seeds, "base_dir": base, "baselines": ""}
    values.update(extra)
    return SimpleNamespace(**values)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    return build_corpus(tmp_path_factory.mktemp("seeds_corpus"))


def test_plan_copies_the_base_config_and_changes_only_seed_and_output_dirs(corpus: Path) -> None:
    driver = _driver()
    root = corpus / "outputs" / "seeds"
    assert driver.command_plan(_args("plan", corpus, root, seeds="7,1234")) == 0
    base = yaml.safe_load((corpus / "config.yaml").read_text(encoding="utf-8"))
    for seed in (7, 1234):
        config = yaml.safe_load((root / f"seed{seed}" / "config.yaml").read_text(encoding="utf-8"))
        assert config["project"]["seed"] == seed
        assert config["outputs"] == {"dir": f"outputs/seeds/seed{seed}", "checkpoints_dir": f"checkpoints/seeds/seed{seed}"}
        assert {k for k in config if config[k] != base[k]} == {"project", "outputs"}  # the algorithm is untouched


def test_the_primary_metrics_are_the_six_preregistered_ones_and_come_first() -> None:
    """Review ruling 2: PR-AUC, R@0.1%, R@1%, unseen benign block rate, ITAdmin cross-host false blocks, BTCE pre-exfil rate."""
    driver = _driver()
    assert [name for name, _ in driver.PRIMARY] == [
        "pr_auc", "recall_at_fpr_0.001", "recall_at_fpr_0.01", "unseen_benign_block_rate", "itadmin_cross_host_logon_fb", "btce_pre_exfil_rate",
    ]
    assert driver.HEADLINE[:6] == driver.PRIMARY and len(set(driver.HEADLINE)) == len(driver.HEADLINE)


def test_run_resume_reuse_and_collect(corpus: Path) -> None:
    driver = _driver()
    root = corpus / "outputs" / "seeds"
    assert driver.command_run(_args("run", corpus, root, seeds="7", skip_ablation_b=True, reuse=[])) == 0
    first = json.loads((root / "seed7" / "mvp_metrics.json").read_text(encoding="utf-8"))
    assert (root / "seed7" / "run.log").exists() and (root / "seed7" / "test_scores_t01.parquet").exists()
    # A completed seed is skipped; a sealed run can be recorded for another seed instead of re-running it.
    assert driver.command_run(
        _args("run", corpus, root, seeds="7,1234", skip_ablation_b=True, reuse=[f"1234={root / 'seed7'}"], baselines="")
    ) == 0
    assert (root / "seed1234" / "REUSED_FROM.txt").exists()
    # The reused run brings its per-event test scores along: the significance tables need them.
    assert (root / "seed1234" / "test_scores_t01.parquet").exists()
    assert json.loads((root / "seed1234" / "mvp_metrics.json").read_text(encoding="utf-8"))["test"] == first["test"]
    # A seed without its config is refused before anything runs.
    with pytest.raises(SystemExit, match="run `plan` first"):
        driver.command_run(_args("run", corpus, root, seeds="99", skip_ablation_b=True, reuse=[]))
    # On resume, a completed run without its paired baselines gets them (and so does a reused one):
    # the baselines are paired with the seed's own holdout, so they cannot be borrowed from another seed.
    assert not (root / "seed7" / "baseline_comparison.json").exists()
    assert driver.command_run(_args("run", corpus, root, seeds="7,1234", skip_ablation_b=True, reuse=[], baselines="isolation_forest")) == 0
    for seed in (7, 1234):
        assert (root / f"seed{seed}" / "baseline_comparison.json").exists() and (root / f"seed{seed}" / "baselines.log").exists()
        assert json.loads((root / f"seed{seed}" / "mvp_metrics.json").read_text(encoding="utf-8"))["test"] == first["test"]  # the run itself was not repeated
    assert driver.command_run(_args("run", corpus, root, seeds="7,1234", skip_ablation_b=True, reuse=[], baselines="isolation_forest")) == 0  # idempotent
    assert driver.command_collect(SimpleNamespace(root=root)) == 0
    stats = json.loads((root / "seed_statistics.json").read_text(encoding="utf-8"))
    assert stats["seeds"] == [7, 1234]
    assert stats["per_seed"]["7"]["reused_from"] is None and stats["per_seed"]["1234"]["reused_from"].endswith("seed7")
    assert stats["per_seed"]["7"]["test_insiders"] == first["splits"]["test_insiders"]  # seen / unseen attribution per seed
    assert set(stats["mean_std"]) == {name for name, _ in driver.HEADLINE}
    text = (root / "seed_statistics.md").read_text(encoding="utf-8")
    assert "mean +/- std" in text and "unseen (cold-start holdout)" in text and "Reused sealed runs" in text
    # The paired baselines are summarised like T01: per seed and mean +/- std, from each seed's own `baseline_comparison.json`.
    paired = stats["paired_baselines"]["isolation_forest"]
    assert set(paired) == {name for name, _ in driver.HEADLINE} and set(paired["roc_auc"]["per_seed"]) == {"7", "1234"}
    for seed in (7, 1234):
        entry = json.loads((root / f"seed{seed}" / "baseline_comparison.json").read_text(encoding="utf-8"))["baselines"]["isolation_forest"]
        assert paired["roc_auc"]["per_seed"][str(seed)] == entry["test"]["roc_auc"]
        assert paired["operating_point_recall"]["per_seed"][str(seed)] == entry["test"]["blocked_at_operating_point"]["recall"]
    # T01's own rows in the comparison file (`t01_full`, `m3_causal_clean`) are not "paired baselines": they are the reference.
    assert set(stats["paired_baselines"]) == {"isolation_forest"} and stats["per_seed"]["7"]["baselines"].keys() == {"isolation_forest"}
    assert "## Paired baselines" in text and "| isolation_forest | roc_auc |" in text and "t01_full | roc_auc" not in text
    assert stats["per_seed"]["7"]["baselines"]["isolation_forest"]["roc_auc"] == paired["roc_auc"]["per_seed"]["7"]


def test_reuse_brings_the_paired_baselines_of_the_sealed_run_along(corpus: Path) -> None:
    driver = _driver()
    root = corpus / "outputs" / "seeds_source"
    assert driver.command_plan(_args("plan", corpus, root, seeds="5")) == 0
    assert driver.command_run(_args("run", corpus, root, seeds="5", skip_ablation_b=True, reuse=[], baselines="isolation_forest")) == 0
    sealed = corpus / "outputs" / "sealed"
    sealed.mkdir(parents=True, exist_ok=True)
    for name in ("mvp_metrics.json", "baseline_comparison.json", "test_scores_t01.parquet", "test_scores_isolation_forest.parquet"):
        shutil.copy2(root / "seed5" / name, sealed / name)
    sealed_auc = json.loads((sealed / "baseline_comparison.json").read_text(encoding="utf-8"))["baselines"]["isolation_forest"]["test"]["roc_auc"]
    fresh = corpus / "outputs" / "seeds_fresh"
    assert driver.command_plan(_args("plan", corpus, fresh, seeds="5")) == 0
    assert driver.command_run(_args("run", corpus, fresh, seeds="5", skip_ablation_b=True, reuse=[f"5={sealed}"], baselines="isolation_forest")) == 0
    # Recorded, not re-run: no training log, and the sealed baselines were copied instead of being fitted again.
    assert not (fresh / "seed5" / "run.log").exists() and not (fresh / "seed5" / "baselines.log").exists()
    assert (fresh / "seed5" / "baseline_comparison.json").read_bytes() == (sealed / "baseline_comparison.json").read_bytes()
    assert (fresh / "seed5" / "test_scores_isolation_forest.parquet").exists()
    assert driver.command_collect(SimpleNamespace(root=fresh)) == 0
    stats = json.loads((fresh / "seed_statistics.json").read_text(encoding="utf-8"))
    assert stats["paired_baselines"]["isolation_forest"]["roc_auc"]["per_seed"] == {"5": sealed_auc}
    assert stats["paired_baselines"]["isolation_forest"]["roc_auc"]["mean_std"].startswith(f"{sealed_auc:.4f} +/- 0.0000")
