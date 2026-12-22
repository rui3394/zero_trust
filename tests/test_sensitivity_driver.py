"""Contracts of the sensitivity driver: one knob per point around the base config, a training knob
refused after the fit, a default re-calibration that reproduces the fitted result bit for bit, and a
collected table whose first row is the base run."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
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
from zt_engine.eval.metrics import to_jsonable  # noqa: E402
from zt_engine.pipeline import TrustPipeline, evaluate_cert, load_cert_stream, load_config, prepare_cert  # noqa: E402

FIT_POINT = "fit_time__models.m5_context.tail_start__1.5"
EVAL_POINTS = {"eval_time__fusion.tail_mass__0.05": "fusion.tail_mass", "eval_time__session_risk.half_life_sec__300": "session_risk.half_life_sec"}
_REFERENCE: dict[str, tuple[dict, Path]] = {}


def _driver():
    spec = importlib.util.spec_from_file_location("run_sensitivity_cert", ROOT / "scripts" / "run_sensitivity_cert.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _leaves(value: object, prefix: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], object]]:
    if isinstance(value, dict):
        return [leaf for key, item in value.items() for leaf in _leaves(item, (*prefix, str(key)))]
    return [(prefix, value)]


def _differences(before: dict, after: dict) -> list[tuple[str, ...]]:
    """Leaves whose value differs (`nan == nan`; the reported fit time is not a result)."""
    old, new = dict(_leaves(before)), dict(_leaves(after))
    out = []
    for path in set(old) | set(new):
        a, b = old.get(path), new.get(path)
        both_floats = isinstance(a, float) and isinstance(b, float)
        same = (math.isnan(a) and math.isnan(b)) or a == b if both_floats else a == b
        if not same and "fit_seconds" not in path:
            out.append(path)
    return sorted(out)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    return build_corpus(tmp_path_factory.mktemp("sensitivity_corpus"))


def _reference(corpus: Path) -> tuple[dict, Path]:
    """The base run of the corpus (once): its metrics as `mvp_metrics.json` and its checkpoint."""
    if str(corpus) not in _REFERENCE:
        config = load_config(corpus / "config.yaml")
        cert, topology = load_cert_stream(config, corpus, corpus / config["processed_data"]["vocab_maps_json"])
        prepared = prepare_cert(cert, config, topology_source=topology)
        pipe = TrustPipeline(config).fit(prepared)
        results = evaluate_cert(pipe, prepared)
        out, checkpoint = corpus / "outputs" / "smoke", corpus / "checkpoints" / "smoke" / "trust_pipeline.pt"
        out.mkdir(parents=True, exist_ok=True)
        (out / "mvp_metrics.json").write_text(json.dumps(to_jsonable(results)), encoding="utf-8")
        pipe.save(checkpoint)
        _REFERENCE[str(corpus)] = results, checkpoint
    return _REFERENCE[str(corpus)]


def _plan(driver, corpus: Path, root: Path) -> dict:
    base = yaml.safe_load((corpus / "config.yaml").read_text(encoding="utf-8"))
    grid = corpus / "grid.yaml"
    grid.write_text(
        yaml.safe_dump(
            {
                "eval_time": {"fusion.tail_mass": [0.05, base["fusion"]["tail_mass"]], "session_risk.half_life_sec": [300.0]},
                "fit_time": {"models.m5_context.tail_start": [1.5]},
            }
        ),
        encoding="utf-8",
    )
    assert driver.command_plan(SimpleNamespace(config=corpus / "config.yaml", root=root, grid=grid, base_dir=corpus, checkpoint=None, reference=None)) == 0
    return json.loads((root / "plan.json").read_text(encoding="utf-8"))


def test_plan_moves_one_knob_per_point_and_refuses_misclassified_ones(corpus: Path, tmp_path: Path) -> None:
    driver = _driver()
    base = yaml.safe_load((corpus / "config.yaml").read_text(encoding="utf-8"))
    root = corpus / "outputs" / "sens"
    plan = _plan(driver, corpus, root)
    # A grid value equal to the base config's value is the reference itself, not a point.
    assert [(p["class"], p["knob"], p["value"]) for p in plan["points"]] == [
        ("eval_time", "fusion.tail_mass", 0.05), ("eval_time", "session_risk.half_life_sec", 300.0), ("fit_time", "models.m5_context.tail_start", 1.5)
    ]
    assert plan["checkpoint"] == str(corpus / "checkpoints" / "smoke" / "trust_pipeline.pt")
    assert plan["reference"] == str(corpus / "outputs" / "smoke")
    config = yaml.safe_load((root / FIT_POINT / "config.yaml").read_text(encoding="utf-8"))
    assert config["models"]["m5_context"]["tail_start"] == 1.5
    assert config["outputs"] == {"dir": f"outputs/sens/{FIT_POINT}", "checkpoints_dir": f"checkpoints/sens/{FIT_POINT}"}
    assert {key for key in config if config[key] != base[key]} == {"models", "outputs"}  # the one knob and nothing else
    assert not (root / "eval_time__fusion.tail_mass__0.05" / "config.yaml").exists()  # evaluation-time points re-fit nothing
    # A knob under the wrong class is refused before anything runs, as is one the base config never sets.
    for grid, message in (
        ({"eval_time": {"models.m5_context.tail_start": [1.5]}}, "consumed while fitting"),
        ({"fit_time": {"fusion.tail_mass": [0.05]}}, "no refit needed"),
        ({"eval_time": {"fusion.absent_knob": [1]}}, "not set in config.yaml"),
        ({"other_time": {"fusion.tail_mass": [0.05]}}, "unknown class"),
    ):
        path = tmp_path / "grid.yaml"
        path.write_text(yaml.safe_dump(grid), encoding="utf-8")
        with pytest.raises(SystemExit, match=message):
            driver.build_plan(base, driver.load_grid(path), base_config=corpus / "config.yaml", base_dir=corpus, root=tmp_path / "r")
    with pytest.raises(SystemExit, match="run `plan` first"):
        driver.command_run(SimpleNamespace(root=tmp_path / "nowhere", base_dir=corpus, only=None, skip_ablation_b=True, checkpoint=None))


def test_only_takes_the_short_class_names_the_usage_line_spells(monkeypatch) -> None:
    """`--only eval|fit` is what the documentation and the notebooks say; the plan spells the classes out."""
    driver = _driver()
    for given, expected in (("eval", "eval_time"), ("fit", "fit_time"), ("eval_time", "eval_time"), ("fit_time", "fit_time")):
        monkeypatch.setattr(sys, "argv", ["run_sensitivity_cert.py", "run", "--root", "outputs/sens", "--only", given])
        assert driver.parse_args().only == expected
    monkeypatch.setattr(sys, "argv", ["run_sensitivity_cert.py", "run", "--root", "outputs/sens", "--only", "evaluation"])
    with pytest.raises(SystemExit):  # the notebook would stop here instead of running every point
        driver.parse_args()


def test_default_recalibration_is_bit_identical_and_training_knobs_are_refused(corpus: Path) -> None:
    driver = _driver()
    reference, checkpoint = _reference(corpus)
    config = load_config(corpus / "config.yaml")
    cert, topology = load_cert_stream(config, corpus, corpus / config["processed_data"]["vocab_maps_json"])
    prepared = prepare_cert(cert, config, topology_source=topology)
    loaded = TrustPipeline.load(checkpoint)
    default = loaded.recalibrate(copy.deepcopy(config), prepared)
    assert _differences(reference, evaluate_cert(default, prepared)) == []
    # An evaluation-time knob moves the result; the channel scores of the stream are reused, not recomputed.
    moved = evaluate_cert(loaded.recalibrate(driver.with_override(config, "fusion.tail_mass", 0.05), prepared, scored=default._score_context()), prepared)
    assert moved["thresholds"] != reference["thresholds"] and _differences(reference, moved)
    with pytest.raises(ValueError, match="models.m5_context.tail_start"):
        loaded.recalibrate(driver.with_override(config, "models.m5_context.tail_start", 1.5), prepared)
    with pytest.raises(ValueError, match="rows"):
        loaded.recalibrate(config, prepared, scored=default._score_context().iloc[:-1])


def test_eval_worker_fit_point_and_collect(corpus: Path) -> None:
    driver = _driver()
    reference, _ = _reference(corpus)
    root = corpus / "outputs" / "sens"
    _plan(driver, corpus, root)
    worker = SimpleNamespace(plan=root / "plan.json", base_dir=corpus, checkpoint=None)
    assert driver.command_eval_worker(worker) == 0
    for name, knob in EVAL_POINTS.items():
        point = json.loads((root / name / "sensitivity_point.json").read_text(encoding="utf-8"))
        assert point["knob"] == knob and point["point_class"] == "eval_time"
        assert point["test"]["malicious_event"]["positives"] == reference["test"]["malicious_event"]["positives"]
    assert driver.command_eval_worker(worker) == 0  # resume: nothing left to do, nothing overwritten
    # A fit-time point runs the base pipeline in its own directory, in an isolated process.
    runner = SimpleNamespace(root=root, base_dir=corpus, only="fit_time", skip_ablation_b=True, checkpoint=None)
    assert driver.command_run(runner) == 0
    fitted = json.loads((root / FIT_POINT / "mvp_metrics.json").read_text(encoding="utf-8"))
    assert fitted["test"]["events"] == reference["test"]["events"]
    assert driver.command_run(runner) == 0  # resume
    assert driver.command_collect(SimpleNamespace(root=root, reference=None)) == 0
    table = json.loads((root / "sensitivity.json").read_text(encoding="utf-8"))
    assert set(table["rows"]) == {"fusion.tail_mass", "session_risk.half_life_sec", "models.m5_context.tail_start"} and table["pending"] == []
    for knob, block in table["rows"].items():
        assert block["default_metrics"]["pr_auc"] == reference["test"]["malicious_event"]["pr_auc"]  # the base run is every knob's default row
        assert len(block["points"]) == 1 and set(table["swing"][knob]) == {name for name, _ in driver.TABLE}
    assert table["rows"]["models.m5_context.tail_start"]["class"] == "fit_time"
    text = (root / "sensitivity.md").read_text(encoding="utf-8")
    assert "**0.01** (default)" in text and "| 0.05 |" in text and "| 300 |" in text and "| 1.5 |" in text
    assert "| value | pr_auc | recall_at_fpr_0.001 |" in text and "itadmin_cross_host_logon_fb" in text  # the six primary metrics first
    assert driver.TABLE[:6] == driver.PRIMARY and text.index("| pr_auc |") < text.index("| roc_auc |")
    assert (root / "sensitivity.png").exists()
