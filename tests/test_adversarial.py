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
    CONTENT_FIELDS,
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
    # The rehearsed content is the insider's own *test-period* attack: every carrier equals one of their keyed test events.
    keyed_test = frame[keyed_test_mask(frame, CONFIG)]
    for user in seen:
        content = lambda rows: set(map(tuple, rows[list(CONTENT_FIELDS)].astype(str).to_numpy()))
        assert content(frame.loc[frame.index[picks[_subjects(frame)[picks] == user]]]) <= content(keyed_test[_subjects(keyed_test) == user])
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
    # The burst (every pair of keyed events a minute apart) is taken apart: no consecutive pair is left inside the
    # default 4 h session reset window, the window U2 accumulates over.
    assert record["session_reset_gap_hours"] == 4.0
    assert record["pairs_within_session_reset"] == {"total": 18, "before": 18, "after": 0}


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


def test_slow_evasion_keeps_every_keyed_event_in_its_own_month() -> None:
    """A late-month campaign of a departed account is compressed into that month, never walked into the
    next one: the roster-absent streak counts months, so a second roster-less month would light the
    departed-account hard gate without any evasion having happened."""
    from zt_engine.data.splits import _causal_ldap_absent_streak

    frame = _stream()
    keyed = frame["eval_is_malicious_event"].to_numpy()
    frame.loc[frame.index[np.flatnonzero(keyed)], "timestamp"] = pd.to_datetime(
        pd.Timestamp("2011-02-25 23:00") + pd.to_timedelta(np.arange(int(keyed.sum())) % 10, unit="m")
    )
    frame["subject_ldap_active"] = frame["timestamp"] < pd.Timestamp("2011-02-01")  # the accounts left the roster in February
    before = frame["timestamp"].to_numpy().copy()
    streak = _causal_ldap_absent_streak(frame)
    assert set(pd.DatetimeIndex(before[keyed]).month) == {2} and (streak[keyed] == 1).all()
    record = evade_slow(frame, CONFIG)
    after = frame["timestamp"].to_numpy()
    moved = after != before
    assert not (moved & ~keyed).any() and moved.sum() == keyed.sum() - 2  # only the keyed events moved; each month's first one is the anchor
    assert (pd.DatetimeIndex(after[keyed]).month == 2).all() and (after[keyed] >= before[keyed]).all()
    assert (after[keyed].max() < np.datetime64("2011-03-01")).tolist()
    assert (_causal_ldap_absent_streak(frame) == streak).all()  # the streak of every event is unchanged
    assert record["insiders"]["U00"]["months"] == 1 and record["insiders"]["U00"]["spacing_hours"] < 24.0
    assert record["insiders"]["U00"]["spacing_hours"] > 4.0 and record["insiders"]["U00"]["pairs_within_session_reset_after"] == 0  # compressed, still apart
    # The counterfactual the confinement prevents: one keyed event pushed into March reads as a second roster-less month.
    strayed = frame.copy()
    strayed.loc[strayed.index[np.flatnonzero(keyed)[0]], "timestamp"] = pd.Timestamp("2011-03-01 00:30")
    strayed = strayed.sort_values("timestamp", kind="stable").reset_index(drop=True)
    assert (_causal_ldap_absent_streak(strayed)[strayed["eval_is_malicious_event"].to_numpy()] == 2).any()


def _late_night_stream() -> pd.DataFrame:
    """`_stream()` with U00's campaign starting late at night and continuing early the next morning."""
    frame = _stream()
    rows = np.flatnonzero((_subjects(frame) == "U00") & frame["eval_is_malicious_event"].to_numpy())
    clock = pd.to_datetime(pd.Timestamp("2011-02-01 23:30") + pd.to_timedelta(np.r_[0, 150, 151 + np.arange(8)], unit="m"))
    frame.loc[frame.index[rows], "timestamp"] = clock  # 23:30, then 02:00 the next day, then a minute apart
    return frame


def test_slow_evasion_counts_the_pairs_the_session_accumulator_can_still_bridge() -> None:
    """The step is not the gap: each event keeps its own time of day, so a late-evening event followed by an
    early-morning one stays closer together than a day. Such pairs are what U2 can still accumulate over;
    the record counts them instead of forcing them apart."""
    record = evade_slow(_late_night_stream(), CONFIG)
    u00 = record["insiders"]["U00"]
    assert u00["consecutive_pairs"] == 9 and u00["pairs_within_session_reset_before"] == 9
    assert u00["spacing_hours"] == 24.0 and u00["pairs_within_session_reset_after"] == 1
    assert record["pairs_within_session_reset"] == {"total": 18, "before": 18, "after": 1} and record["session_reset_gap_hours"] == 4.0
    frame = _late_night_stream()
    evade_slow(frame, CONFIG)
    rows = np.flatnonzero((_subjects(frame) == "U00") & frame["eval_is_malicious_event"].to_numpy())
    placed = pd.DatetimeIndex(frame.loc[frame.index[rows], "timestamp"].to_numpy())
    assert placed[1] - placed[0] == pd.Timedelta(hours=2, minutes=30)  # one day apart on the calendar, 2.5 h apart on the clock
    # The window is the config's: a reset gap shorter than that pair counts it as split (and the first pair of the
    # original campaign, 2.5 h apart, as already split before the move).
    narrow = evade_slow(_late_night_stream(), {**CONFIG, "session_risk": {"reset_gap_sec": 3600.0}})
    assert narrow["session_reset_gap_hours"] == 1.0 and narrow["pairs_within_session_reset"] == {"total": 18, "before": 17, "after": 0}


def test_cover_evasion_never_leaves_the_keyed_events_month_or_the_test_period() -> None:
    frame = _stream()
    keyed_rows = np.flatnonzero(frame["eval_is_malicious_event"].to_numpy())
    # One campaign five minutes into March, the other twenty minutes before the test period ends.
    frame.loc[frame.index[keyed_rows[:10]], "timestamp"] = pd.to_datetime(pd.Timestamp("2011-03-01 00:05") + pd.to_timedelta(np.arange(10), unit="m"))
    frame.loc[frame.index[keyed_rows[10:]], "timestamp"] = pd.to_datetime(pd.Timestamp("2011-05-31 23:40") + pd.to_timedelta(np.arange(10), unit="m"))
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    keyed = keyed_test_mask(frame, CONFIG)
    assert keyed.sum() == 20
    extended = evade_cover(frame, CONFIG, cover=6, minutes=30, seed=3)
    inserted = extended[extended["event_id"].astype(str).str.startswith("eg6-cover-")]
    times = pd.DatetimeIndex(inserted["timestamp"])
    assert (times >= pd.Timestamp("2011-03-01")).all() and (times < pd.Timestamp("2011-06-01")).all()
    march, may = times[:60], times[60:]
    assert (march.month == 3).all() and (march.min() == pd.Timestamp("2011-03-01"))  # the -30 / -20 / -10 minutes were clamped
    assert (may.month == 5).all() and (may.max() == pd.Timestamp("2011-05-31 23:59:59"))  # so were the +10 / +20 / +30 minutes
    own = pd.DatetimeIndex(extended.loc[keyed_test_mask(extended, CONFIG), "timestamp"].to_numpy())
    assert (own.to_numpy() == frame.loc[keyed, "timestamp"].to_numpy()).all()  # the keyed events did not move


def test_run_plan_puts_clean_first_for_evasion_conditions(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_adversarial_cert", ROOT / "scripts" / "run_adversarial_cert.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    assert driver.planned_conditions(["main"], "", tmp_path, resume=False) == list(driver.CONDITION_SETS["main"])
    assert driver.planned_conditions(["evasion"], "", tmp_path, resume=False) == ["clean", *driver.CONDITION_SETS["evasion"]]
    # `clean` is asked for once and runs first, whatever order the sets and the extra conditions came in.
    assert driver.planned_conditions(["evasion"], "evade:slow", tmp_path, resume=False) == ["clean", "evade:slow", "evade:cover", "evade:slow+cover"]
    assert driver.planned_conditions(["evasion"], "poison:0.05", tmp_path, resume=False) == ["clean", *driver.CONDITION_SETS["evasion"], "poison:0.05"]
    # On resume, a finished `clean` counts only when the fitted models the evasion rows re-score are on disk.
    driver._result_path(tmp_path, "clean").write_text("{}", encoding="utf-8")
    assert driver.planned_conditions(["evasion"], "", tmp_path, resume=False)[0] == "clean"
    # Its result exists but the fitted models do not: clean runs again.
    assert driver.planned_conditions(["evasion"], "", tmp_path, resume=True) == ["clean", *driver.CONDITION_SETS["evasion"]]
    for name in driver.CLEAN_FIT.values():
        (tmp_path / "clean" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "clean" / name).write_bytes(b"x")
    assert driver.planned_conditions(["evasion"], "", tmp_path, resume=True) == list(driver.CONDITION_SETS["evasion"])
    assert driver.planned_conditions(["evasion"], "", tmp_path, resume=True, baselines=False) == list(driver.CONDITION_SETS["evasion"])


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


def test_adversarial_worker_fits_poisoned_streams_and_rescores_evasion_with_the_clean_models(tmp_path: Path) -> None:
    """End to end on the synthetic corpus: `clean` and `poison:*` fit T01, IsolationForest and ISFL-AE on their own
    stream; `clean` keeps the fitted models, and `evade:*` re-scores those on the manipulated stream; `collect` renders it."""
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
    worker = lambda condition: SimpleNamespace(base_dir=base, root=root, config=base / "config.yaml", condition=condition, skip_baselines=False)  # noqa: E731
    # Without the models `clean` fits, an evasion condition is refused instead of quietly re-training.
    with pytest.raises(SystemExit, match="re-scores"):
        driver.command_worker(worker("evade:slow"))
    for condition in ("clean", "poison:0.05", "evade:slow"):
        assert driver.command_worker(worker(condition)) == 0
    assert driver._clean_fit_ready(root) and sorted(p.name for p in (root / "clean").iterdir()) == sorted(driver.CLEAN_FIT.values())
    assert driver.command_collect(SimpleNamespace(root=root)) == 0
    results = json.loads((root / "adversarial_results.json").read_text(encoding="utf-8"))
    assert results["order"] == ["clean", "poison:0.05", "evade:slow"]
    for condition in results["order"]:
        record = results["conditions"][condition]
        assert {"t01", "isolation_forest", "isfl_ae"} <= set(record)
        for method in ("t01", "isolation_forest", "isfl_ae"):
            assert all(0.0 <= record[method][key] <= 1.0 for key in ("roc_auc", "pr_auc", "recall_at_fpr_0.01")), (condition, method)
        assert record["t01"]["insiders_detected"].count("/") == 1  # "detected/insiders with keyed test events"
        assert (root / "scores" / f"t01_{driver._tag(condition)}.parquet").exists()
        expected = driver.FIT_SOURCE["clean" if condition.startswith("evade:") else "own"]
        assert record["model_fit"] == expected
        assert all(record[m]["fit_source"] == ("clean" if condition.startswith("evade:") else "own") for m in ("t01", "isolation_forest", "isfl_ae"))
    clean, poisoned, evaded = (results["conditions"][c] for c in results["order"])
    assert clean["manipulation"] == {"condition": "clean"}
    assert poisoned["manipulation"]["poisoned_rows"] > 0 and set(poisoned["manipulation"]["insiders"]) == set(clean["t01"]["test_insiders"]["seen"])
    assert clean["t01"]["positives"] == poisoned["t01"]["positives"] == evaded["t01"]["positives"] > 0
    assert all(evaded[m]["fit_seconds"] is None for m in ("t01", "isolation_forest", "isfl_ae"))  # nothing was fitted
    assert clean["t01"]["fit_seconds"] > 0 and evaded["manipulation"]["slow"]["insiders"]  # ... and the attack was spread
    # The slow record says what U2 can still accumulate over: pairs of keyed events inside the session reset window.
    pairs = evaded["manipulation"]["slow"]["pairs_within_session_reset"]
    assert pairs["total"] > 0 and pairs["after"] <= pairs["before"] <= pairs["total"]
    text = (root / "adversarial_results.md").read_text(encoding="utf-8")
    assert "| `clean` |" in text and "| `poison:0.05` |" in text and "| `evade:slow` |" in text
    assert "T01 V2.0 (ours)" in text and "ISFL-AE (TIFS'26)" in text and driver.FIT_SOURCE["clean"] in text
    assert "## Slow evasion: in-month steps and session linkage" in text and f"{pairs['before']}/{pairs['total']} before -> {pairs['after']}/{pairs['total']} after" in text
    # A user-subset config (cert_parquet != cert_full_parquet) is refused: the suite poisons the whole stream.
    config["processed_data"]["cert_full_parquet"] = "data/processed/cert_full.parquet"
    (base / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(SystemExit, match="full stream"):
        driver.command_worker(SimpleNamespace(base_dir=base, root=root, config=base / "config.yaml", condition="clean", skip_baselines=True))
