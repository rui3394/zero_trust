"""Contracts of the multi-seed driver: one isolated process per seed, private directories, resume,
reuse of a sealed run, and the per-seed insider bookkeeping the r6.2 cold-start numbers need."""

from __future__ import annotations

import importlib.util
import json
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
    assert driver.command_collect(SimpleNamespace(root=root)) == 0
    stats = json.loads((root / "seed_statistics.json").read_text(encoding="utf-8"))
    assert stats["seeds"] == [7, 1234]
    assert stats["per_seed"]["7"]["reused_from"] is None and stats["per_seed"]["1234"]["reused_from"].endswith("seed7")
    assert stats["per_seed"]["7"]["test_insiders"] == first["splits"]["test_insiders"]  # seen / unseen attribution per seed
    assert set(stats["mean_std"]) == {name for name, _ in driver.HEADLINE}
    text = (root / "seed_statistics.md").read_text(encoding="utf-8")
    assert "mean +/- std" in text and "unseen (cold-start holdout)" in text and "Reused sealed runs" in text
