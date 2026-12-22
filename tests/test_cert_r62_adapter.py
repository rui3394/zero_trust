"""CERT r6.2 admission contracts: answer layouts, window repair, insider attribution, sparse validation.

The r6.2 release differs from r5.2 in four ways the evaluation must get right: flat answer files, a
malformed window bound in `insiders.csv`, an impersonation scenario whose keyed events sit under a
borrowed account, and a validation window without a single positive.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zt_engine.etl import build_parquet  # noqa: E402
from zt_engine.etl.cert_adapter import _attach_answers, load_cert_answers  # noqa: E402
from zt_engine.eval.metrics import compute_pre_exfil_lead_time  # noqa: E402

INSIDERS_CSV = """dataset,scenario,details,user,start,end
5.2,1,r5.2-1-AAA0001.csv,AAA0001,01/02/2010 01:02:03,01/03/2010 01:02:03
5.2,1,r5.2-1-BBB0002.csv,BBB0002,01/04/2010 01:02:03,01/05/2010 01:02:03
6.2,1,r6.2-1.csv,ACM2278,8/18/2010 21:47:42,08/24/2010 03:48:51
6.2,3,r6.2-3.csv,PLJ1771,8/12/2010 08:09:00,08/12/2010 16:11:39
6.2,4,r6.2-4.csv,CDE1846,/21/2011 11:43:39,04/25/2011 17:55:00
6.2,5,r6.2-5.csv,MBG3183,10/12/2010 13:21:59,10/12/2010 13:22:56
"""
# The public r6.2 mirror: one flat file per scenario (`source,{id},date,user,...`).
R62_FLAT = {
    "r6.2-1.csv": 'logon,"{A1}","08/18/2010 21:47:42","ACM2278","PC-8431","Logon"\n',
    # S3 is an impersonation scenario: the last keyed event is recorded under the borrowed account.
    "r6.2-3.csv": (
        'email,"{B6}","08/12/2010 08:09:00","PLJ1771","PC-7272","a@b.com","","","C"\n'
        'logon,"{L9}","08/13/2010 19:22:52","HIS1706","PC-3999","Logon"\n'
    ),
    "r6.2-4.csv": 'logon,"{S4}","02/21/2011 11:43:39","CDE1846","PC-7773","Logon"\n',
    "r6.2-5.csv": 'http,"{H5}","10/12/2010 13:21:59","MBG3183","PC-3906","https://x","WWW Upload"\n',
}
# The public r5.2 layout: scenario 1 is shared by two insiders here (29 in the release), one file
# each inside the scenario folder, and `{D2}` is listed under both of them (r5.2 has two such events).
R52_NESTED = {
    "r5.2-1-AAA0001.csv": (
        'device,"{D1}","01/02/2010 03:04:05","AAA0001","PC-1","R:\\a","Connect"\n'
        'logon,"{D2}","01/04/2010 03:04:05","BBB0002","PC-1","Logon"\n'
    ),
    "r5.2-1-BBB0002.csv": (
        'device,"{D2}","01/04/2010 03:04:05","BBB0002","PC-1","R:\\a","Connect"\n'
        'logon,"{D3}","01/05/2010 03:04:05","BBB0002","PC-2","Logon"\n'
    ),
}


def _write_flat_answers(tmp_path: Path) -> Path:
    (tmp_path / "insiders.csv").write_text(INSIDERS_CSV, encoding="utf-8")
    for name, text in R62_FLAT.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def _write_nested_answers(tmp_path: Path) -> Path:
    (tmp_path / "insiders.csv").write_text(INSIDERS_CSV, encoding="utf-8")
    (tmp_path / "r5.2-1").mkdir()
    for name, text in R52_NESTED.items():
        (tmp_path / "r5.2-1" / name).write_text(text, encoding="utf-8")
    return tmp_path


# --------------------------------------------------------------------------- answer loading
def test_flat_r62_layout_is_read_and_the_malformed_window_is_repaired(tmp_path: Path) -> None:
    insiders, keyed = load_cert_answers(_write_flat_answers(tmp_path), dataset_tag="6.2")
    assert set(insiders["user"]) == {"ACM2278", "PLJ1771", "CDE1846", "MBG3183"}
    # `/21/2011 11:43:39` cannot be parsed: the window opens at the insider's first keyed event.
    cde = insiders.set_index("user").loc["CDE1846"]
    assert cde["start"] == pd.Timestamp("2011-02-21 11:43:39") and cde["end"] == pd.Timestamp("2011-04-25 17:55:00")
    assert insiders.attrs["repaired_window_rows"] == 1
    # Every keyed event is listed by its scenario's insider, the borrowed-account row included.
    assert keyed == {"A1": ("ACM2278",), "B6": ("PLJ1771",), "L9": ("PLJ1771",), "S4": ("CDE1846",), "H5": ("MBG3183",)}


def test_r52_scenario_shared_by_several_insiders_keeps_every_keyed_event_with_its_performer(tmp_path: Path) -> None:
    """r5.2 scenarios 1-4 hold dozens of insiders each: a scenario number identifies nobody. The first
    adapter revision mapped scenario -> one insider and credited all of r5.2 to four people."""
    insiders, listed = load_cert_answers(_write_nested_answers(tmp_path), dataset_tag="5.2")
    assert insiders["user"].tolist() == ["AAA0001", "BBB0002"] and insiders.attrs["repaired_window_rows"] == 0
    assert listed == {"D1": ("AAA0001",), "D2": ("AAA0001", "BBB0002"), "D3": ("BBB0002",)}
    events = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2010-01-02 03:04:05"] * 2 + ["2010-01-04 03:04:05", "2010-01-05 03:04:05"]),
            "subject_id": ["AAA0001", "BBB0002", "ZZZ0009", "BBB0002"],
            "event_id": ["D1", "D2", "D2", "D3"],
            "subject_role_tier": ["Engineer"] * 4,
        }
    )
    out = _attach_answers(events, insiders, listed)
    assert out["eval_is_malicious_event"].tolist() == [True, True, True, True]
    assert out["eval_scenario_id"].tolist() == [1, 1, 1, 1]
    # A performer that is one of the listing insiders is the insider; any other account (a borrowed
    # one) is credited to the first listing insider; both rows of `{D2}` keep their own performer.
    assert out["eval_insider_id"].tolist() == ["AAA0001", "BBB0002", "AAA0001", "BBB0002"]


def test_an_insider_listed_twice_in_one_tag_is_refused(tmp_path: Path) -> None:
    (tmp_path / "insiders.csv").write_text(
        INSIDERS_CSV + "6.2,5,r6.2-5.csv,MBG3183,10/12/2010 13:21:59,10/12/2010 13:22:56\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="more than once"):
        load_cert_answers(tmp_path, dataset_tag="6.2")


@pytest.mark.parametrize("tag", ["6.2", "7.0"])
def test_a_tag_without_keyed_events_is_an_error_never_zero_positives(tmp_path: Path, tag: str) -> None:
    """`6.2`: a layout the adapter does not recognise would quietly evaluate on zero positives."""
    (tmp_path / "insiders.csv").write_text(INSIDERS_CSV, encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError)):
        load_cert_answers(tmp_path, dataset_tag=tag)


# --------------------------------------------------------------------------- attribution
def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2010-08-13 19:22:52", "2010-09-01 09:00:00", "2010-08-12 16:00:00", "2011-01-05 10:00:00"]
            ),
            "subject_id": ["HIS1706", "HIS1706", "PLJ1771", "HIS1706"],
            "event_id": ["L9", "x1", "x2", "x3"],
            "subject_role_tier": ["Engineer"] * 4,
        }
    )


def test_impersonated_events_are_credited_to_the_insider_not_the_borrowed_account(tmp_path: Path) -> None:
    insiders, keyed = load_cert_answers(_write_flat_answers(tmp_path), dataset_tag="6.2")
    out = _attach_answers(_events(), insiders, keyed)
    assert out["eval_is_malicious_event"].tolist() == [True, False, False, False]
    assert out["eval_scenario_id"].tolist() == [3, 0, 3, 0]  # the borrowed row carries its owner's scenario
    assert out["eval_insider_id"].tolist() == ["PLJ1771", "", "PLJ1771", ""]
    assert out["eval_is_insider_window"].tolist() == [False, False, True, False]
    from zt_engine.models.base import insider_identity

    assert insider_identity(out).tolist() == ["PLJ1771", "HIS1706", "PLJ1771", "HIS1706"]


def test_insider_identity_falls_back_to_the_subject_on_legacy_frames() -> None:
    from zt_engine.models.base import insider_identity

    legacy = pd.DataFrame({"subject_id": ["u1", "u2"], "eval_is_malicious_event": [True, False]})
    assert insider_identity(legacy).tolist() == ["u1", "u2"]


def _vocab(users: list[str]) -> dict:
    return {
        "version": 1,
        "note": "",
        "enums": {"subject_role_tier": ["Engineer"], "action_canonical": ["Logon"], "subject_domain": ["D"]},
        "datasets": {build_parquet.CERT_KEY: {"subject_id": users, "host_id": ["PC-1"], "asset_id": ["a"], "source_type": ["logon"]}},
    }


def _canonical_frame(subjects: list[str]) -> pd.DataFrame:
    n = len(subjects)
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2010-01-01"] * n), "subject_id": subjects, "host_id": ["PC-1"] * n,
            "asset_id": ["a"] * n, "source_type": ["logon"] * n, "subject_role_tier": ["Engineer"] * n,
            "subject_domain": ["D"] * n, "action_canonical": ["Logon"] * n, "subject_supervisor_id": [""] * n,
            "asset_sensitivity": [3] * n, "device_alert_level": [0.0] * n, "exfil_channel_flag": [False] * n,
            "is_own_host": pd.array([pd.NA] * n, dtype="boolean"), "cross_domain_flag": [False] * n,
        }
    )


def test_insider_attribution_survives_the_parquet_code_round_trip() -> None:
    vocab = _vocab(["u1", "u2"])
    frame = _canonical_frame(["u1", "u2"]).assign(eval_scenario_id=[1, 0], eval_insider_id=["u2", ""])
    encoded = build_parquet._encode(frame, build_parquet.CERT_KEY, vocab)
    assert encoded["eval_insider_id"].tolist() == [1, -1] and str(encoded["eval_insider_id"].dtype) == "int16"
    decoded = build_parquet._decode(encoded, build_parquet.CERT_KEY, vocab)
    assert decoded["eval_insider_id"].astype(str).tolist() == ["u2", ""]


def test_encode_refuses_a_vocabulary_wider_than_its_integer_code(monkeypatch: pytest.MonkeyPatch) -> None:
    users = [f"u{i}" for i in range(200)]
    monkeypatch.setattr(build_parquet, "CODE_DTYPES", {**build_parquet.CODE_DTYPES, "subject_id": "int8"})
    with pytest.raises(ValueError, match="subject_id"):
        build_parquet._encode(_canonical_frame(users), build_parquet.CERT_KEY, _vocab(users))


# --------------------------------------------------------------------------- sparse validation
@pytest.mark.parametrize("positives", [0, 1])
def test_fusion_and_metrics_survive_a_validation_window_with_zero_or_one_positive(positives: int) -> None:
    from zt_engine.engine.fusion import EXTENDED_MODEL_ORDER, TailRiskFusion
    from zt_engine.eval.metrics import compute_low_fpr_metrics

    rng = np.random.RandomState(0)
    labels = np.zeros(2000, dtype=bool)
    labels[:positives] = True
    trust = rng.uniform(0.2, 1.0, size=(2000, 6))
    confidence = rng.uniform(0.2, 0.9, size=(2000, 6))
    metrics = compute_low_fpr_metrics(labels, 1.0 - trust[:, 0])
    # No positive: no curve (NaN, no recall keys). One positive: a curve, however coarse.
    assert bool(np.isnan(metrics["roc_auc"])) == (positives == 0)
    assert ("recall_at_fpr_0.01" in metrics) is (positives == 1)
    fusion = TailRiskFusion(names=EXTENDED_MODEL_ORDER, fixed_mode="noisy_or").fit(trust, confidence, ~labels, labels)
    assert fusion.is_fitted and fusion.mode == "noisy_or"
    assert ("logistic" in fusion.comparison) is (positives == 1)
    assert len(fusion.fuse(trust, confidence)) == 2000


def test_lead_time_and_scenario_recall_enumerate_scenario_five_and_credit_impersonation() -> None:
    from zt_engine.engine.mock_pep import DecisionAction
    from zt_engine.pipeline import per_scenario_recall

    rows = [  # (time, subject, scenario, insider attribution, keyed, blocked)
        ("2010-08-12 16:07:53", "PLJ1771", 3, "PLJ1771", True, True),
        ("2010-08-13 19:22:52", "HIS1706", 3, "PLJ1771", True, False),  # borrowed account, insider's event
        ("2010-09-01 09:00:00", "HIS1706", 0, "", False, False),  # the borrowed account on its own
        ("2010-10-12 13:21:59", "MBG3183", 5, "MBG3183", True, True),
        ("2010-10-12 13:22:04", "MBG3183", 5, "MBG3183", True, False),
    ]
    scored = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([r[0] for r in rows]),
            "subject_id": [r[1] for r in rows],
            "eval_scenario_id": np.array([r[2] for r in rows], dtype="int8"),
            "eval_insider_id": [r[3] for r in rows],
            "eval_is_malicious_event": [r[4] for r in rows],
            "eval_is_insider_window": [False] * len(rows),
            "exfil_channel_flag": [False] * len(rows),
            "action_canonical": ["Logon"] * len(rows),
            "decision": [DecisionAction.BLOCK if r[5] else DecisionAction.ALLOW for r in rows],
        }
    )
    blocked = scored["decision"].isin({DecisionAction.BLOCK}).to_numpy()
    lead = compute_pre_exfil_lead_time(scored, blocked)
    assert set(lead["by_scenario"]) == {"scenario_3", "scenario_5"}
    assert lead["overall"]["insiders_in_test"] == 2 and lead["overall"]["insiders_detected"] == 2
    assert lead["by_scenario"]["scenario_3"]["insiders_in_test"] == 1  # HIS1706 is not a second insider
    per = per_scenario_recall(scored)
    assert set(per) == {"scenario_3", "scenario_5"}
    assert per["scenario_3"]["insiders"] == ["PLJ1771"] and per["scenario_3"]["event_recall"] == 0.5
    assert per["scenario_5"]["insiders"] == ["MBG3183"] and per["scenario_5"]["blocked_events"] == 1


# --------------------------------------------------------------------------- configuration
NON_ALGORITHM_SECTIONS = {"project", "raw_data", "processed_data", "mvp_sampling", "split", "outputs", "evaluation"}


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name, base_name",
    [
        ("mvp_local_r62_cpu.yaml", "mvp_local_cpu.yaml"),
        ("colab_t4_full_r62.yaml", "colab_t4_full.yaml"),
        ("colab_t4_full_r62_calendar.yaml", "colab_t4_full.yaml"),
    ],
)
def test_r62_configs_differ_from_the_sealed_v20_only_in_paths_split_and_the_ablation_switch(name: str, base_name: str) -> None:
    config, base = _load(name), _load(base_name)
    assert set(config) == set(base)
    assert {k for k in config if config[k] != base[k]} <= NON_ALGORITHM_SECTIONS
    assert config["raw_data"]["cert_dataset_tag"] == "6.2" and config["raw_data"]["cert_r52_dir"] == "datasets/cert_r6.2"
    assert config["fusion"]["mode"] == "noisy_or" and config["training"]["purge_train_malicious"] is False
    assert config["project"]["seed"] == 42 and config["split"]["unseen_user_ratio"] == base["split"]["unseen_user_ratio"]
    # Review ruling 8: on protocol B the purge ablation purges nothing (0 answer-keyed events in the train period), so
    # it is switched off; on protocol A (the r5.2 calendar, whose train period holds the 2010 attacks) it stays on.
    protocol_b = config["split"]["val"] == ["2010-06-01", "2010-07-31"]
    assert config["evaluation"]["run_ablation_b"] is (not protocol_b)


def test_r62_outputs_never_collide_with_each_other_or_with_the_sealed_runs() -> None:
    sealed = _load("colab_t4_full.yaml")
    local, colab, calendar = _load("mvp_local_r62_cpu.yaml"), _load("colab_t4_full_r62.yaml"), _load("colab_t4_full_r62_calendar.yaml")
    assert local["split"] == colab["split"]  # the local dev set validates the primary protocol
    dirs = {sealed["outputs"]["dir"], local["outputs"]["dir"], colab["outputs"]["dir"], calendar["outputs"]["dir"]}
    ckpts = {sealed["outputs"]["checkpoints_dir"], local["outputs"]["checkpoints_dir"], colab["outputs"]["checkpoints_dir"], calendar["outputs"]["checkpoints_dir"]}
    assert len(dirs) == 4 and len(ckpts) == 4
    assert colab["processed_data"] == calendar["processed_data"]  # the ETL is split-independent: one ETL, two runs
    assert not colab["processed_data"]["cert_parquet"].startswith(sealed["processed_data"]["cert_parquet"])


# The public r6.2 answer calendar (`insiders.csv`, tag 6.2), pinned: the split decision is checked against it.
R62_INSIDER_WINDOWS = {
    1: ("2010-08-18 21:47:42", "2010-08-24 03:48:51"),
    2: ("2011-02-07 12:28:06", "2011-03-04 12:30:25"),
    3: ("2010-08-12 08:09:00", "2010-08-12 16:11:39"),
    4: ("2011-02-21 11:43:39", "2011-04-25 17:55:00"),  # start repaired from the first keyed event
    5: ("2010-10-12 13:21:59", "2010-10-12 13:22:56"),  # `http`-only: outside the logon / device / file control plane
}
CONTROL_PLANE_EVENTS = {1: 15, 2: 70, 3: 12, 4: 64, 5: 0}  # answer-keyed logon / device / file events per scenario


def _overlaps(window: tuple[str, str], period: list[str]) -> bool:
    start, end = (pd.Timestamp(v) for v in window)
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1]) + pd.Timedelta(seconds=86399)
    return start <= hi and end >= lo


@pytest.mark.parametrize(
    "config_name, expected_test, expected_events",
    [
        # Campaign coverage: every insider's calendar window, so every observable one (161 events).
        ("colab_t4_full_r62.yaml", {1, 2, 3, 4, 5}, 161),
        # The r5.2 calendar: S1 / S3 are trained on and never tested (134 events).
        ("colab_t4_full_r62_calendar.yaml", {2, 4}, 134),
    ],
)
def test_r62_split_covers_the_pinned_answer_calendar(config_name: str, expected_test: set[int], expected_events: int) -> None:
    split = _load(config_name)["split"]
    in_test = {s for s, window in R62_INSIDER_WINDOWS.items() if _overlaps(window, split["test"])}
    in_val = {s for s, window in R62_INSIDER_WINDOWS.items() if _overlaps(window, split["val"])}
    assert in_test == expected_test
    assert in_val == set()  # zero validation positives: `fusion.mode` must stay `noisy_or`
    # S5 lies inside the campaign-coverage test window and still contributes nothing: `http`-only.
    assert CONTROL_PLANE_EVENTS[5] == 0 and 5 not in in_val
    assert sum(CONTROL_PLANE_EVENTS[s] for s in in_test) == expected_events


# --------------------------------------------------------------------------- a miniature r6.2-shaped release
R62_UNITS = (  # every functional unit of the r6.2 LDAP, with the sensitivity the r5.2 rule gives it
    "1 - Adminstration", "2 - ResearchAndEngineering_Commercial", "3 - ResearchAndEngineering_Government_Domestic",
    "4 - ResearchAndEngineering_Government_Foreign", "5 - Manufacturing_Commercial", "6 - Manufacturing_Government",
    "7 - Finance", "8 - SalesAndMarketing_Commercial", "9 - SalesAndMarketing_Government", "10 - PurchasingAndContracts",
)


def test_every_functional_unit_of_both_releases_gets_the_same_sensitivity_rule() -> None:
    from zt_engine.etl.cert_adapter import DOMAIN_SENSITIVITY, UNKNOWN_DOMAIN
    from zt_engine.schema import AssetSensitivity

    expected = {
        "2 - ResearchAndEngineering_Commercial": 1, "3 - ResearchAndEngineering_Government_Domestic": 1,
        "4 - ResearchAndEngineering_Government_Foreign": 1,  # R&D documents: c1
        "5 - Manufacturing_Commercial": 2, "6 - Manufacturing_Government": 2,  # manufacturing: c2
        "1 - Adminstration": 3, "7 - Finance": 3, "8 - SalesAndMarketing_Commercial": 3,
        "9 - SalesAndMarketing_Government": 3, "10 - PurchasingAndContracts": 3,  # every other unit: c3
    }
    assert {unit: DOMAIN_SENSITIVITY.get(unit, AssetSensitivity.C3_LOW) for unit in R62_UNITS} == expected
    assert DOMAIN_SENSITIVITY["2 - ResearchAndEngineering"] == 1 and DOMAIN_SENSITIVITY["3 - Manufacturing"] == 2  # r5.2, unchanged
    assert UNKNOWN_DOMAIN not in DOMAIN_SENSITIVITY


def _mini_release(tmp_path: Path, *, file_activity: str = "File Copy") -> Path:
    """The smallest r6.2-shaped release: flat answer files, one LDAP month, decoys and the three tables."""
    answers = tmp_path / "answers"
    answers.mkdir()
    (answers / "insiders.csv").write_text(INSIDERS_CSV, encoding="utf-8")
    for name, text in R62_FLAT.items():
        (answers / name).write_text(text, encoding="utf-8")
    # S1 keys a removable-media copy as well; S3's borrowed-account logon is `{L9}` (already keyed above).
    (answers / "r6.2-1.csv").write_text(
        'logon,"{A1}","08/18/2010 21:47:42","ACM2278","PC-8431","Logon"\n'
        + r'file,"{F1}","08/18/2010 22:00:00","ACM2278","PC-8431","R:\keylogger.exe","File Copy",True,False,"x"' + "\n",
        encoding="utf-8",
    )
    ldap = tmp_path / "LDAP"
    ldap.mkdir()
    (ldap / "2010-08.csv").write_text(
        "employee_name,user_id,email,role,projects,business_unit,functional_unit,department,team,supervisor\n"
        "Boss One,BOSS0001,b@x,Manager,p,b,2 - ResearchAndEngineering_Commercial,2 - Research,t,\n"
        "Ann C,ACM2278,a@x,Engineer,p,b,2 - ResearchAndEngineering_Commercial,2 - Research,t,Boss One\n"
        "Hal S,HIS1706,h@x,Engineer,p,b,5 - Manufacturing_Commercial,3 - Assembly,t,\n"
        "Meg B,MBG3183,m@x,Salesman,p,b,9 - SalesAndMarketing_Government,2 - Sales,t,\n",
        encoding="utf-8",
    )
    (tmp_path / "decoy_file.csv").write_text('"decoy_filename","pc"\n' + r"C:\decoy\plan.docx,PC-3906" + "\n", encoding="utf-8")
    (tmp_path / "logon.csv").write_text(
        "id,date,user,pc,activity\n"
        "{A1},08/18/2010 21:47:42,ACM2278,PC-8431,Logon\n"
        "{L9},08/13/2010 19:22:52,HIS1706,PC-3999,Logon\n"
        "{X1},08/13/2010 10:00:00,HIS1706,PC-3999,Logon\n",
        encoding="utf-8",
    )
    (tmp_path / "device.csv").write_text(
        "id,date,user,pc,file_tree,activity\n" + r"{D1},08/18/2010 21:50:00,ACM2278,PC-8431,R:\a,Connect" + "\n", encoding="utf-8"
    )
    (tmp_path / "file.csv").write_text(
        "id,date,user,pc,filename,activity,to_removable_media,from_removable_media,content\n"
        + fr"{{F1}},08/18/2010 22:00:00,ACM2278,PC-8431,R:\keylogger.exe,{file_activity},True,False,sentences here" + "\n"
        + r"{F2},08/18/2010 22:05:00,ACM2278,PC-8431,C:\docs\a.docx,File Delete,False,False,more" + "\n"
        + r"{F3},08/13/2010 11:00:00,HIS1706,PC-3999,C:\docs\x.docx,File Open,False,True,from a stick" + "\n"
        + r"{F4},10/12/2010 13:21:59,MBG3183,PC-3906,C:\decoy\plan.docx,File Open,False,False,decoy" + "\n"
        + r"{F5},10/12/2010 13:22:30,MBG3183,PC-3906,C:\sales\p.pptx,File Open,False,False,plain" + "\n",
        encoding="utf-8",
    )
    return tmp_path


def test_miniature_r62_release_maps_copy_delete_units_and_keys(tmp_path: Path) -> None:
    from zt_engine.etl.cert_adapter import iter_cert_canonical_chunks
    from zt_engine.schema import CANONICAL_FIELDS

    chunks = list(iter_cert_canonical_chunks(_mini_release(tmp_path), dataset_tag="6.2"))
    frame = pd.concat(chunks, ignore_index=True).set_index("event_id")
    # `device_alert_level` is derived later by the Parquet builder from the mount state; everything else is here.
    assert len(frame) == 9 and set(CANONICAL_FIELDS) - {"device_alert_level"} <= set(frame.columns)
    assert not {"content", "filename", "file_tree", "activity", "user", "pc", "date", "id"} & set(frame.columns)
    assert frame["action_canonical"].to_dict() == {
        "A1": "Logon", "X1": "Logon", "L9": "Logon", "D1": "Device_Event",
        "F1": "File_Write", "F2": "File_Write", "F3": "File_Read", "F4": "File_Read", "F5": "File_Read",
    }
    assert frame["exfil_channel_flag"].to_dict() == {
        "A1": False, "X1": False, "L9": False, "D1": False, "F1": True, "F2": False, "F3": False, "F4": False, "F5": False,
    }
    assert bool(frame.loc["D1", "usb_mounted"]) and not frame["usb_mounted"].drop("D1").any()
    assert frame.loc[frame["eval_is_decoy_hit"], "subject_id"].tolist() == ["MBG3183"]
    # Asset sensitivity follows the subject's unit (R&D 1, Manufacturing 2, Sales 3); a decoy is always 1.
    assert frame["asset_sensitivity"].to_dict() == {"F1": 1, "F2": 1, "F3": 2, "F4": 1, "F5": 3, "A1": 3, "X1": 3, "L9": 3, "D1": 3}
    assert frame.loc["F1", "asset_id"] == "removable|2 - ResearchAndEngineering_Commercial|exe"
    assert frame.loc["F3", "asset_id"] == "local|5 - Manufacturing_Commercial|docx" and frame.loc["F4", "asset_id"].startswith("decoy|")
    assert frame.loc["A1", "subject_supervisor_id"] == "BOSS0001" and frame.loc["F3", "subject_supervisor_id"] == ""
    # The LDAP join reached every row: engineers stay `Engineer`, a salesman falls back to `Other`.
    assert (frame.loc[frame["subject_id"] != "MBG3183", "subject_role_tier"] == "Engineer").all()
    assert (frame.loc[frame["subject_id"] == "MBG3183", "subject_role_tier"] == "Other").all()
    assert set(frame.loc[frame["eval_is_malicious_event"]].index) == {"A1", "F1", "L9"}
    assert frame.loc["L9", "eval_insider_id"] == "PLJ1771" and frame.loc["L9", "eval_scenario_id"] == 3
    assert frame.loc["F1", "eval_insider_id"] == "ACM2278" and frame.loc["X1", "eval_insider_id"] == ""


def test_an_activity_without_a_canonical_action_is_refused(tmp_path: Path) -> None:
    from zt_engine.etl.cert_adapter import iter_cert_canonical_chunks

    with pytest.raises(ValueError, match="File Move"):
        list(iter_cert_canonical_chunks(_mini_release(tmp_path, file_activity="File Move"), dataset_tag="6.2"))
