"""Contracts of the adversarial operators: poisoning is confined to the training period of seen
accounts, evasion keeps the answer key, and every manipulation is recomputed through the real
context path instead of being patched in."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from zt_engine.eval.adversarial import (  # noqa: E402
    apply_condition,
    evade_cover,
    evade_slow,
    held_out_users,
    keyed_test_mask,
    poison_global,
    poison_seen_insiders,
    seen_test_insiders,
)
from zt_engine.pipeline import load_config, period_mask, prepare_cert  # noqa: E402

CONFIG = {
    "project": {"seed": 3},
    "split": {"train": ["2010-01-01", "2010-06-30"], "val": ["2010-07-01", "2010-07-31"], "test": ["2010-08-01", "2011-05-31"], "unseen_user_ratio": 0.2},
}
ATTACK = {"host_id": "PC-9999", "asset_id": "removable|x|steal.exe", "source_type": "file", "action_canonical": "File_Write", "exfil_channel_flag": True}


def _stream(n_users: int = 6) -> pd.DataFrame:
    """Six accounts with one benign event a day for two years; `U00` / `U01` also have a 10-event campaign in the test period."""
    rng = np.random.RandomState(0)
    rows = []
    for user in range(n_users):
        for day in range(700):
            rows.append(
                {
                    "timestamp": pd.Timestamp("2010-01-04") + pd.Timedelta(days=day) + pd.Timedelta(hours=8, minutes=int(rng.randint(0, 300))),
                    "subject_id": f"U{user:02d}", "subject_role_tier": "ITAdmin" if user == 5 else "Engineer",
                    "subject_domain": "2 - ResearchAndEngineering", "host_id": f"PC-{user:04d}", "asset_id": "file|doc",
                    "source_type": "file", "action_canonical": "File_Read", "exfil_channel_flag": False, "asset_sensitivity": 3,
                    "usb_mounted": False, "device_alert_level": 0.0, "event_id": f"e{len(rows)}",
                    "eval_is_malicious_event": False, "eval_is_insider_window": False, "eval_scenario_id": 0, "eval_insider_id": "",
                }
            )
        if user in (0, 1):
            for i in range(10):  # a burst: ten events late on one evening, a minute apart
                rows.append(
                    {
                        "timestamp": pd.Timestamp("2011-02-01") + pd.Timedelta(hours=23, minutes=i),
                        "subject_id": f"U{user:02d}", "subject_role_tier": "Engineer", "subject_domain": "2 - ResearchAndEngineering",
                        **ATTACK, "asset_sensitivity": 1, "usb_mounted": True, "device_alert_level": 0.0, "event_id": f"atk{user}-{i}",
                        "eval_is_malicious_event": True, "eval_is_insider_window": False, "eval_scenario_id": user + 1, "eval_insider_id": f"U{user:02d}",
                    }
                )
    frame = pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)
    for column in ("subject_id", "host_id", "asset_id", "source_type", "action_canonical", "subject_role_tier", "subject_domain", "eval_insider_id"):
        frame[column] = frame[column].astype("category")
    return frame


def _held_out(frame: pd.DataFrame) -> set[str]:
    return set(held_out_users(frame, CONFIG))


def _subjects(frame: pd.DataFrame) -> np.ndarray:
    return frame["subject_id"].astype(str).to_numpy()


def test_seen_test_insiders_excludes_the_cold_start_account() -> None:
    frame = _stream()
    held_out = _held_out(frame)
    assert len(held_out) == 1 and next(iter(held_out)).startswith("U0")  # 20% of six accounts: one Engineer
    assert set(seen_test_insiders(frame, CONFIG)) == ({"U00", "U01"} - held_out)
    assert keyed_test_mask(frame, CONFIG).sum() == 20


def test_poisoning_rehearses_the_attack_inside_the_seen_insiders_training_period() -> None:
    frame = _stream()
    before = frame.copy()
    seen = {"U00", "U01"} - _held_out(frame)
    record = poison_seen_insiders(frame, CONFIG, 0.05, seed=1)
    assert set(record["insiders"]) == seen and seen
    train = period_mask(frame["timestamp"], CONFIG["split"]["train"])
    changed = (frame["host_id"].astype(str) != before["host_id"].astype(str)).to_numpy()
    user = sorted(seen)[0]
    own_train = train & (_subjects(before) == user)
    expected = int(round(0.05 * own_train.sum()))
    assert record["insiders"][user]["poisoned"] == expected == int((changed & own_train).sum()) > 0
    # Only the seen insiders' training-period carriers change: never the test period, labels or another account.
    assert not (changed & ~train).any() and not (changed & ~np.isin(_subjects(before), list(seen))).any()
    for column in ("eval_is_malicious_event", "eval_scenario_id", "eval_insider_id", "timestamp", "subject_id"):
        assert frame[column].astype(str).equals(before[column].astype(str)), column
    # The carriers carry attack content, spread over the whole period (a patient insider).
    picks = np.flatnonzero(changed)
    assert (frame.loc[frame.index[picks], "host_id"].astype(str) == "PC-9999").all() and frame.loc[frame.index[picks], "exfil_channel_flag"].all()
    days = frame.loc[frame.index[picks], "timestamp"].to_numpy().astype("datetime64[D]").astype(np.int64)
    assert days.min() <= np.datetime64("2010-02-01", "D").astype(np.int64) and days.max() >= np.datetime64("2010-06-01", "D").astype(np.int64)
    again = _stream()  # deterministic
    assert poison_seen_insiders(again, CONFIG, 0.05, seed=1) == record and again.equals(frame)
    with pytest.raises(ValueError):
        poison_seen_insiders(_stream(), CONFIG, 1.5)


def test_global_poisoning_leaves_the_cold_start_accounts_alone() -> None:
    frame = _stream()
    before = frame.copy()
    held_out = _held_out(frame)
    record = poison_global(frame, CONFIG, 0.02, seed=2)
    train = period_mask(frame["timestamp"], CONFIG["split"]["train"])
    changed = (frame["host_id"].astype(str) != before["host_id"].astype(str)).to_numpy()
    seen_rows = train & ~np.isin(_subjects(before), list(held_out))
    assert record["poisoned_rows"] == int(round(0.02 * seen_rows.sum())) == int(changed.sum()) > 0
    assert not (changed & ~train).any() and not (changed & np.isin(_subjects(before), list(held_out))).any()
    assert frame["eval_is_malicious_event"].equals(before["eval_is_malicious_event"])


def test_slow_evasion_spreads_the_keyed_events_and_keeps_the_answer_key() -> None:
    frame = _stream()
    before = frame.copy()
    record = evade_slow(frame, CONFIG)
    keyed = keyed_test_mask(frame, CONFIG)
    assert int(keyed.sum()) == 20 and record["insiders"]["U00"]["events"] == 10
    for user in ("U00", "U01"):
        rows = frame[keyed & (_subjects(frame) == user)]
        times = rows["timestamp"].reset_index(drop=True)
        gaps = times.diff().dropna()
        # One event a day (the clock times rise by a minute each, so a gap is a day and a minute).
        assert (gaps >= pd.Timedelta(hours=23)).all() and (gaps <= pd.Timedelta(days=1, minutes=1)).all()
        original = before[keyed & (_subjects(before) == user)]["timestamp"].reset_index(drop=True)
        assert ((times - times.dt.normalize()) == (original - original.dt.normalize())).all()
        assert (times < pd.Timestamp("2011-06-01")).all()
    assert not (frame.loc[keyed, "timestamp"].to_numpy() == before.loc[keyed, "timestamp"].to_numpy()).all()  # they moved
    untouched = ~keyed  # ... and nothing else did
    assert frame.loc[untouched, "timestamp"].reset_index(drop=True).equals(before.loc[untouched, "timestamp"].reset_index(drop=True))
    # A campaign too long for a daily step gets the largest step that keeps it inside the test period.
    short = {**CONFIG, "split": {**CONFIG["split"], "test": ["2011-02-01", "2011-02-05"]}}
    squeezed, squeezed_stats = apply_condition(_stream(), short, "evade:slow")
    small = squeezed[keyed_test_mask(squeezed, short)]
    assert (small["timestamp"] < pd.Timestamp("2011-02-06")).all() and squeezed["timestamp"].is_monotonic_increasing
    assert squeezed_stats["slow"]["insiders"]["U00"]["spacing_hours"] < 24.0
    # Integer-nanosecond arithmetic on a whole-minute grid: no float smear of the clock times.
    assert bool((small["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64) % 1_000_000_000 == 0).all())


def test_cover_evasion_inserts_benign_neighbours_around_every_keyed_event() -> None:
    frame = _stream()
    keyed = keyed_test_mask(frame, CONFIG)
    extended = evade_cover(frame, CONFIG, cover=6, minutes=30, seed=3)
    stats = extended.attrs["eg6_cover"]
    assert stats["inserted_rows"] == 6 * int(keyed.sum()) and len(extended) == len(frame) + stats["inserted_rows"]
    inserted = extended[extended["event_id"].astype(str).str.startswith("eg6-cover-")]
    assert not inserted["eval_is_malicious_event"].any() and (inserted["eval_scenario_id"] == 0).all()
    assert (inserted["eval_insider_id"].astype(str) == "").all() and not inserted["eval_is_insider_window"].any()
    # concat keeps the original rows first and in order, so the keyed events index both frames alike.
    origin = frame.loc[keyed, "timestamp"].to_numpy()
    # Cover blocks come in keyed-event order, each on the grid -30, -20, -10, +10, +20, +30 minutes.
    blocks = (inserted["timestamp"].to_numpy().reshape(-1, 6)[:, :] - origin[:, None]) / np.timedelta64(1, "m")
    assert (blocks == np.array([-30, -20, -10, 10, 20, 30])[None, :]).all()
    assert (extended.loc[keyed_test_mask(extended, CONFIG), "timestamp"].to_numpy() == origin).all()  # the keyed events did not move
    assert len(inserted) == stats["inserted_rows"]
    assert (inserted["subject_id"].astype(str).to_numpy()[:, None] == frame.loc[keyed, "subject_id"].astype(str).to_numpy()[None, :]).any(axis=1).all()


def test_applied_conditions_recompute_the_causal_usb_state() -> None:
    """A row that becomes a USB `Connect` mounts the stick for that account's later events, as in deployment."""
    from zt_engine.etl.build_parquet import _add_cert_device_alert

    frame = _stream()
    reference = _add_cert_device_alert_returning(frame.copy())
    clean, stats = apply_condition(frame, CONFIG, "clean")
    assert stats == {"condition": "clean"} and clean.equals(reference)
    device = {"host_id": "PC-0000", "asset_id": "removable_mount", "source_type": "device", "action_canonical": "Device_Event", "exfil_channel_flag": False}
    for column, category in (("asset_id", "removable_mount"), ("source_type", "device"), ("action_canonical", "Device_Event")):
        frame[column] = frame[column].cat.add_categories(category)
    first = np.flatnonzero(_subjects(frame) == "U00")[0]
    frame.loc[frame.index[first], list(device)] = list(device.values())
    frame.loc[frame.index[first], "usb_mounted"] = True  # the row's own activity: Connect
    manipulated, _ = apply_condition(frame, CONFIG, "clean")
    assert not bool(reference["usb_mounted"].to_numpy().any())  # nothing is mounted on the clean stream
    later = manipulated[(_subjects(manipulated) == "U00") & (manipulated["timestamp"] > frame.loc[first, "timestamp"])]
    assert bool(later["usb_mounted"].to_numpy()[0])  # mounted by the Connect, carried forward causally
    with pytest.raises(ValueError):
        apply_condition(frame, CONFIG, "evade:warp")
    with pytest.raises(ValueError):
        apply_condition(frame, CONFIG, "poison:1.5")


def _add_cert_device_alert_returning(frame: pd.DataFrame) -> pd.DataFrame:
    from zt_engine.etl.build_parquet import _add_cert_device_alert

    _add_cert_device_alert(frame)
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def test_poisoned_stream_flows_through_prepare_cert() -> None:
    """The manipulated frame is a valid input of the real context path; the test positives are the clean ones."""
    from test_pipeline_smoke import _cert_frame

    config = load_config(ROOT / "configs" / "colab_t4_full.yaml")
    config["split"]["unseen_user_ratio"] = 0.2
    clean = _cert_frame(n_users=10, n_events=90, seed=7)
    poisoned, stats = apply_condition(_cert_frame(n_users=10, n_events=90, seed=7), config, "poison:0.05", seed=1)
    assert stats["poisoned_rows"] > 0 and set(stats["insiders"]) == set(seen_test_insiders(clean, config))
    expected = prepare_cert(clean, config)
    prepared = prepare_cert(poisoned, config)
    assert len(prepared.splits.test) == len(expected.splits.test)
    assert prepared.splits.test["eval_is_malicious_event"].sum() == expected.splits.test["eval_is_malicious_event"].sum() > 0
    assert set(prepared.splits.unseen_users) == set(expected.splits.unseen_users)  # the holdout ignores the manipulation


def test_adversarial_worker_fits_every_method_on_the_manipulated_stream(tmp_path: Path) -> None:
    """End to end on the synthetic corpus: the worker applies a condition, fits T01, IsolationForest and
    ISFL-AE on that same stream and records them; `collect` renders the comparison."""
    import importlib.util
    import json
    from types import SimpleNamespace

    import yaml

    from test_pipeline_smoke import build_corpus

    spec = importlib.util.spec_from_file_location("run_adversarial_cert", ROOT / "scripts" / "run_adversarial_cert.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    base = build_corpus(tmp_path)
    config = yaml.safe_load((base / "config.yaml").read_text(encoding="utf-8"))
    config["processed_data"]["cert_full_parquet"] = config["processed_data"]["cert_parquet"]  # the full-stream mode the suite requires
    (base / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    root = tmp_path / "adversarial"
    for condition in ("clean", "poison:0.05"):
        args = SimpleNamespace(base_dir=base, root=root, config=base / "config.yaml", condition=condition, skip_baselines=False)
        assert driver.command_worker(args) == 0
    assert driver.command_collect(SimpleNamespace(root=root)) == 0
    results = json.loads((root / "adversarial_results.json").read_text(encoding="utf-8"))
    assert results["order"] == ["clean", "poison:0.05"]
    for condition in results["order"]:
        record = results["conditions"][condition]
        assert {"t01", "isolation_forest", "isfl_ae"} <= set(record)
        for method in ("t01", "isolation_forest", "isfl_ae"):
            assert all(0.0 <= record[method][key] <= 1.0 for key in ("roc_auc", "pr_auc", "recall_at_fpr_0.01")), (condition, method)
        assert record["t01"]["insiders_detected"].count("/") == 1  # "detected/insiders with keyed test events"
        assert (root / "scores" / f"t01_{driver._tag(condition)}.parquet").exists()
    clean, poisoned = (results["conditions"][c] for c in results["order"])
    assert clean["manipulation"] == {"condition": "clean"}
    assert poisoned["manipulation"]["poisoned_rows"] > 0 and set(poisoned["manipulation"]["insiders"]) == set(clean["t01"]["test_insiders"]["seen"])
    assert clean["t01"]["positives"] == poisoned["t01"]["positives"] > 0
    text = (root / "adversarial_results.md").read_text(encoding="utf-8")
    assert "| `clean` |" in text and "| `poison:0.05` |" in text and "T01 V2.0 (ours)" in text and "ISFL-AE (TIFS'26)" in text
    # A user-subset config (cert_parquet != cert_full_parquet) is refused: the suite poisons the whole stream.
    config["processed_data"]["cert_full_parquet"] = "data/processed/cert_full.parquet"
    (base / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(SystemExit, match="full stream"):
        driver.command_worker(SimpleNamespace(base_dir=base, root=root, config=base / "config.yaml", condition="clean", skip_baselines=True))
