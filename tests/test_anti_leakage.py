"""Mandatory anti-leakage, causality, temporal split, and Parquet contract tests."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow running tests before editable installation (`pip install -e .`)
ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zt_engine.schema import (  # noqa: E402
    CANONICAL_FIELDS,
    FORBIDDEN_CHEAT_KEYWORDS,
    M3_FEATURE_COLUMNS,
    SUPPORT_MODEL_INPUT_COLUMNS,
    find_leaking_columns,
)

PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "datasets"
CERT_FULL = PROCESSED / "cert_r52_canonical.parquet"
CERT_MVP = PROCESSED / "cert_r52_mvp300.parquet"
SPEDIA = PROCESSED / "spedia_canonical.parquet"
VOCAB = PROCESSED / "vocab_and_maps.json"
MODELS = ("m1_identity", "m2_device", "m3_behavior", "m4_permission", "m5_context")
# Columns of the raw logs that must never survive into a canonical Parquet.
FORBIDDEN_RAW_COLUMNS = {
    "content", "Content", "Description", "Full_log", "Level", "Agent_name", "Url", "Command", "Path",
    "Filename", "file_tree", "filename", "activity", "Activity", "Action", "User", "id", "date", "pc",
}


def need(path: Path) -> Path:
    """Skip (never fail) when a build artifact has not been produced on this machine yet."""
    if not path.exists():
        pytest.skip(f"{path.name} is missing; run `python scripts/run_etl.py` first")
    return path


def vocab() -> dict:
    return json.loads(need(VOCAB).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- 1. feature whitelist
def test_no_forbidden_features_in_m3_inputs() -> None:
    """Assert schema whitelist rejects cheat words, eval_* labels, metadata leaks, and Wazuh Level."""
    safe_m3_cols = [c for c in CANONICAL_FIELDS if c != "device_alert_level"]
    assert find_leaking_columns(safe_m3_cols) == []

    unsafe_cols = [
        "eval_is_malicious_event",
        "Agent_name_atacante",
        "host_simulation",
        "Description",
        "content",
        "Level",
        "device_alert_level",
        "url_wikileaks_hit",
        "dropbox_flag",
        "keylogger_flag",
    ]
    detected = find_leaking_columns(unsafe_cols)
    assert len(detected) == len(unsafe_cols)
    assert len(FORBIDDEN_CHEAT_KEYWORDS) >= 6
    for word in ("wikileaks", "dropbox", "keylogger", "jobs", "eval_wazuh_level", "atacante", "_simulation", "eval_scenario_id"):
        assert find_leaking_columns([f"feat_{word}_flag"]) == [f"feat_{word}_flag"]


def test_m3_and_fusion_feature_lists_are_clean() -> None:
    """The *real* feature lists used by M3 and the fusion layer are leak-free by construction."""
    from zt_engine.data.splits import CONTEXT_OUTPUT_COLUMNS
    from zt_engine.models.features import M3_RAW_INPUT_COLUMNS, encode_m3, fit_feature_spec
    from zt_engine.models.m3_behavior import M3_FEATURE_COLUMNS as M3_MODULE_COLUMNS

    assert M3_MODULE_COLUMNS == M3_FEATURE_COLUMNS
    assert find_leaking_columns(M3_FEATURE_COLUMNS) == []
    assert find_leaking_columns(CONTEXT_OUTPUT_COLUMNS) == []
    # The Wazuh / USB alert channel may be read by M2 alone, never by M3.
    assert "device_alert_level" not in M3_FEATURE_COLUMNS
    assert "device_alert_level" in SUPPORT_MODEL_INPUT_COLUMNS
    assert find_leaking_columns(SUPPORT_MODEL_INPUT_COLUMNS, allow_device_alert_level=True) == []
    assert find_leaking_columns(SUPPORT_MODEL_INPUT_COLUMNS) == ["device_alert_level"]
    # Identity / label-adjacent columns are not M3 inputs either.
    for col in ("subject_id", "host_id", "subject_ldap_active", "eval_scenario_id", "session_user_mismatch"):
        assert col not in M3_FEATURE_COLUMNS

    # And the tensor builder really only reads those columns: drop every other column and it
    # must still produce exactly the whitelisted tensors.
    frame = _synthetic_context_frame(n_users=2, n_events=8)
    spec = fit_feature_spec(frame)
    assert find_leaking_columns(M3_RAW_INPUT_COLUMNS) == [] and "asset_id" in M3_RAW_INPUT_COLUMNS
    tensors = encode_m3(frame[list(M3_RAW_INPUT_COLUMNS)], spec)
    assert tensors["cat"].shape == (len(frame), len(M3_FEATURE_COLUMNS) - 8) and tensors["num"].shape[1] == 8


def test_cheat_word_switch_cannot_be_enabled() -> None:
    from zt_engine.models.m3_behavior import BehaviorTrustModel

    with pytest.raises(ValueError):
        BehaviorTrustModel(allow_cheat_words=True)
    assert BehaviorTrustModel().causal_only is True


# --------------------------------------------------------------------------- 2. strict causality
def _synthetic_context_frame(n_users: int = 24, n_events: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    roles = ["ITAdmin", "Sup", "Engineer", "LineWorker", "FieldOps", "Other"]
    actions = ["Logon", "Logoff", "File_Read", "File_Write", "Device_Event"]
    rows = []
    for user in range(n_users):
        start = pd.Timestamp("2010-01-04 08:00:00") + pd.Timedelta(hours=3 * user)
        for i in range(n_events):
            rows.append(
                {
                    "timestamp": start + pd.Timedelta(minutes=17 * i),
                    "subject_id": f"U{user:03d}",
                    "host_id": f"PC-{user:04d}" if rng.rand() > 0.05 else "PC-9999",
                    "asset_id": f"removable|D|{rng.choice(['doc', 'pdf', 'txt'])}",
                    "subject_role_tier": roles[user % len(roles)],
                    "subject_domain": "D",
                    "action_canonical": actions[int(rng.randint(len(actions)))],
                    "asset_sensitivity": int(rng.choice([1, 2, 3])),
                    "host_class": int(rng.choice([1, 1, 1, 3])),
                    "hour_of_day": int(rng.randint(6, 20)),
                    "is_off_hours": bool(rng.rand() < 0.2),
                    "is_weekend": bool(rng.rand() < 0.1),
                    "exfil_channel_flag": bool(rng.rand() < 0.2),
                    "cross_domain_flag": bool(rng.rand() < 0.1),
                    "log_time_gap": float(rng.rand()),
                    "recent_cross_host_count": int(rng.randint(0, 3)),
                    "subject_supervisor_id": "",
                    "subject_ldap_active": True,
                    "eval_is_malicious_event": False,
                    "eval_is_insider_window": False,
                }
            )
    return pd.DataFrame(rows)


def _fitted_m3(*, causal_only: bool, seed: int = 0):
    import torch

    from zt_engine.models.m3_behavior import M3TrainData, BehaviorTrustModel

    torch.manual_seed(seed)
    frame = _synthetic_context_frame(seed=seed)
    model = BehaviorTrustModel(causal_only=causal_only, window_size=20, hidden_dim=16, device="cpu")
    model.fit(M3TrainData(df=frame, loss_mask=np.ones(len(frame), dtype=bool)), epochs=1, batch_size=16, seed=seed)
    return model


def _perturb_later_steps(base: pd.DataFrame, t: int, rng: np.random.RandomState) -> pd.DataFrame:
    later = base.copy()
    idx = np.arange(t + 1, len(base))
    later.loc[idx, "action_canonical"] = rng.choice(["Logon", "File_Write", "Device_Event"], size=len(idx))
    later.loc[idx, "hour_of_day"] = rng.randint(0, 24, size=len(idx))
    later.loc[idx, "host_class"] = rng.choice([0, 1, 3, 4], size=len(idx))
    later.loc[idx, "asset_sensitivity"] = rng.choice([1, 2, 3], size=len(idx))
    later.loc[idx, "exfil_channel_flag"] = rng.rand(len(idx)) < 0.5
    later.loc[idx, "recent_cross_host_count"] = rng.randint(0, 9, size=len(idx))
    later.loc[idx, "log_time_gap"] = rng.rand(len(idx))
    later.loc[idx, "asset_id"] = [f"removable|D|{e}" for e in rng.choice(["exe", "zip"], size=len(idx))]
    return later


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_strict_causal_masking(seed: int) -> None:
    """Verify perturbing step >= t+1 leaves step t risk score unchanged (< 1e-6)."""
    model = _fitted_m3(causal_only=True, seed=seed)
    rng = np.random.RandomState(seed)
    n = 20
    base = _synthetic_context_frame(n_users=1, n_events=n, seed=seed + 100)
    t = int(rng.randint(0, n - 1))

    before = model.score_frame(base)
    after = model.score_frame(_perturb_later_steps(base, t, rng))
    # Everything up to and including step t must be independent of the future.
    assert np.max(np.abs(before.trust[: t + 1] - after.trust[: t + 1])) < 1e-6
    assert np.max(np.abs(before.confidence[: t + 1] - after.confidence[: t + 1])) < 1e-6
    assert np.max(np.abs(before.extras["nll_ratio"][: t + 1] - after.extras["nll_ratio"][: t + 1])) < 1e-6

    # The assertion is not vacuous: the non-causal ablation (full attention + bidirectional
    # recurrence) really does leak the future into step t.
    control = _fitted_m3(causal_only=False, seed=seed)
    clean = control.score_frame(base)
    leaked = max(np.max(np.abs(clean.trust[: t + 1] - control.score_frame(_perturb_later_steps(base, t, rng)).trust[: t + 1])) for _ in range(5))
    assert leaked > 1e-6


def test_explicit_graph_is_strictly_lower_triangular() -> None:
    from zt_engine.data.graph_builder import build_causal_subsession_window, causal_mask

    rng = np.random.RandomState(0)
    adj, feats = build_causal_subsession_window(rng.rand(20, 6), window_size=50, host_codes=rng.randint(0, 3, 20), asset_codes=rng.randint(0, 3, 20))
    assert feats.shape == (20, 6) and adj.shape == (20, 20)
    assert np.count_nonzero(adj[np.triu_indices(20, k=1)]) == 0  # j > i is exactly zero
    assert np.allclose(adj.sum(axis=1), 1.0) and (adj > 0).sum(axis=1).min() >= 1
    adj_long, feats_long = build_causal_subsession_window(rng.rand(80, 6), window_size=50)
    assert feats_long.shape == (50, 6) and adj_long.shape == (50, 50)  # only the most recent 50
    assert np.count_nonzero(adj_long[np.triu_indices(50, k=1)]) == 0
    assert causal_mask(4).tolist() == [
        [True, False, False, False], [True, True, False, False], [True, True, True, False], [True, True, True, True],
    ]


def test_windows_never_mix_subjects_or_exceed_size() -> None:
    from zt_engine.models.features import build_windows

    frame = _synthetic_context_frame(n_users=5, n_events=123)
    windows = build_windows(frame, window_size=50)
    assert windows.n_windows == 5 * 3
    assert np.diff(windows.offsets).max() <= 50
    users = frame["subject_id"].astype(str).to_numpy()[windows.order]
    for a, b in zip(windows.offsets, windows.offsets[1:]):
        assert len(set(users[a:b])) == 1
    with pytest.raises(ValueError):
        build_windows(frame, window_size=0)


# --------------------------------------------------------------------------- 3. temporal split & owner table
def _tiny_org_frame() -> pd.DataFrame:
    rows = []
    plan = {  # user: (role, pc, logons in train, logons in val, logons in test)
        "A": ("Engineer", "PC-1", 6, 5, 2),
        "B": ("Engineer", "PC-1", 4, 20, 1),
        "C": ("ITAdmin", "PC-2", 100, 3, 3),
        "D": ("Engineer", "PC-3", 50, 10, 10),
    }
    for user, (role, pc, n_train, n_val, n_test) in plan.items():
        for period, start, count in (("train", "2010-02-01", n_train), ("val", "2010-11-02", n_val), ("test", "2011-02-01", n_test)):
            for i in range(count):
                rows.append(
                    {
                        "timestamp": pd.Timestamp(start) + pd.Timedelta(hours=i),
                        "subject_id": user,
                        "host_id": pc,
                        "subject_role_tier": role,
                        "subject_domain": "D",
                        "action_canonical": "Logon",
                        "asset_sensitivity": 3,
                        "subject_supervisor_id": "B" if user == "A" else "",
                        "subject_ldap_active": True,
                        "eval_is_malicious_event": False,
                    }
                )
    return pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)


SPLIT_CFG = {
    "train": ["2010-01-01", "2010-10-31"], "val": ["2010-11-01", "2010-12-31"],
    "test": ["2011-01-01", "2011-05-31"], "unseen_user_ratio": 0.25,
}


def test_strict_temporal_split_and_train_only_pc_owner() -> None:
    """Verify chronological split ordering and train-only non-ITAdmin `dedicated_owner_pc` fit."""
    from zt_engine.data.splits import fit_dedicated_owner_pc, fit_train_only_artifacts, make_strict_temporal_split

    frame = _tiny_org_frame()
    train = frame[frame["timestamp"] < "2010-11-01"]
    train.attrs["split"] = "train"
    artifacts = fit_train_only_artifacts(train)

    # (a) ownership uses train logons only, never ITAdmin logons, and needs >= 60% share.
    assert fit_dedicated_owner_pc(train, threshold=0.60) == {"PC-1": "A", "PC-3": "D"}  # PC-2 is ITAdmin-only
    assert artifacts["owner_pc_map"] == {"PC-1": "A", "PC-3": "D"}
    assert fit_dedicated_owner_pc(train, threshold=0.90) == {"PC-3": "D"}  # A holds 60%, not 90%

    # (b) the fitter refuses anything that is not tagged as the train partition.
    for name in ("val", "test"):
        part = frame.copy()
        part.attrs["split"] = name
        with pytest.raises(ValueError):
            fit_dedicated_owner_pc(part)

    # (c) strict chronological ordering, and the cold-start holdout touches neither fit nor val.
    splits = make_strict_temporal_split(frame, SPLIT_CFG, seed=42)
    assert splits.train["timestamp"].max() < splits.val["timestamp"].min() <= splits.val["timestamp"].max() < splits.test["timestamp"].min()
    assert len(splits.unseen_users) == 1
    assert not splits.train["subject_id"].isin(splits.unseen_users).any()
    assert not splits.val["subject_id"].isin(splits.unseen_users).any()
    assert splits.unseen_users_test["subject_id"].isin(splits.unseen_users).all()
    assert len(splits.test) == len(splits.unseen_users_test) + len(splits.test[~splits.test["subject_id"].isin(splits.unseen_users)])
    assert make_strict_temporal_split(frame, SPLIT_CFG, seed=42).unseen_users == splits.unseen_users  # deterministic

    # (d) injection for val/test rows reads the train-fitted table; it never refits on them.
    from zt_engine.data.splits import apply_train_fitted_context

    owner_map = artifacts["owner_pc_map"]
    val_rows = frame[(frame["timestamp"] >= "2010-11-01") & (frame["timestamp"] < "2011-01-01")]
    injected = apply_train_fitted_context(val_rows, owner_map, baseline_stats=artifacts)
    a_rows = injected[injected["subject_id"] == "A"]
    assert a_rows["is_own_host"].all() and (a_rows["host_class"] == 1).all()
    # B floods PC-1 with 20 validation logons: the train-fitted table still says PC-1 is A's.
    assert owner_map == {"PC-1": "A", "PC-3": "D"}
    assert not injected[injected["subject_id"] == "B"]["is_own_host"].iloc[0]
    assert injected["cross_domain_flag"].dtype == bool


def test_host_relationship_refresh_is_causal_and_stranger_aware() -> None:
    """Host classes come from the stream's own past; a newcomer to somebody's PC is a stranger."""
    from zt_engine.data.splits import HOST_CLASS_OTHER_DEDICATED, HOST_CLASS_OWN, _host_classes

    rows = []
    base = pd.Timestamp("2010-01-04 08:00:00")
    for i in range(1000):  # the owner works on PC-1 all the time
        rows.append((base + pd.Timedelta(hours=i), "owner", "PC-1", "Engineer", ""))
    for i in range(30):  # a newcomer logs on later
        rows.append((pd.Timestamp("2010-06-01 08:00:00") + pd.Timedelta(hours=i), "newbie", "PC-1", "Engineer", ""))
    for i in range(60):  # and a supervisor has a PC of their own
        rows.append((base + pd.Timedelta(hours=i), "boss", "PC-2", "Sup", ""))
    frame = pd.DataFrame(rows, columns=["timestamp", "subject_id", "host_id", "subject_role_tier", "subject_supervisor_id"])
    frame["subject_supervisor_id"] = np.where(frame["subject_id"] == "owner", "boss", "")
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)

    owner_map = {"PC-1": "owner", "PC-2": "boss"}
    host_class, rel = _host_classes(frame, owner_map)
    by_pair = pd.Series(host_class).groupby([frame["subject_id"], frame["host_id"]]).first()
    assert by_pair[("owner", "PC-1")] == HOST_CLASS_OWN and by_pair[("boss", "PC-2")] == HOST_CLASS_OWN
    # A newcomer on the owner's dedicated PC: a stranger, not "own".
    assert (host_class[frame["subject_id"].to_numpy() == "newbie"] == HOST_CLASS_OTHER_DEDICATED).all()
    # Causality: the class of an event never depends on later events.
    truncated = frame[frame["timestamp"] < "2010-06-02"]
    early, _ = _host_classes(truncated, owner_map)
    assert (early == host_class[: len(truncated)]).all()


# --------------------------------------------------------------------------- real-data contracts
def test_real_data_split_boundaries_and_owner_purity() -> None:
    """Full CERT topology: strict ordering, owner table free of ITAdmin / held-out users."""
    import pyarrow.parquet as pq

    from zt_engine.data.splits import assert_strict_ordering
    from zt_engine.etl.build_parquet import load_canonical
    from zt_engine.pipeline import load_config, load_topology_source, prepare_cert

    need(CERT_MVP), need(CERT_FULL), need(VOCAB)
    config = load_config(ROOT / "configs" / "mvp_local_cpu.yaml")
    cert = load_canonical(CERT_MVP, VOCAB)
    prepared = prepare_cert(cert, config, topology_source=load_topology_source(CERT_FULL))
    splits, artifacts = prepared.splits, prepared.artifacts
    assert_strict_ordering(splits)
    assert splits.train["timestamp"].max() < pd.Timestamp("2010-11-01")
    assert splits.test["timestamp"].min() >= pd.Timestamp("2011-01-01")
    assert prepared.ctx["timestamp"].max() < pd.Timestamp("2011-06-01")

    owner = artifacts["owner_pc_map"]
    roles = prepared.ctx.groupby("subject_id", observed=True)["subject_role_tier"].first()
    assert owner, "owner table must not be empty"
    assert not (roles.reindex(list(owner.values())) == "ITAdmin").any()
    assert not set(owner.values()) & set(splits.unseen_users)
    assert artifacts["fit_split"] == "train" and artifacts["fit_scope"] == "full_train_stream"

    # Independent recomputation from the coded Parquet: train period, seen users, non-admin
    # logons that are not answer-keyed malicious events, >= 60% share of the PC.
    table = pq.read_table(
        CERT_FULL, columns=["timestamp", "subject_id", "host_id", "action_canonical", "subject_role_tier", "eval_is_malicious_event"]
    ).to_pandas()
    book = vocab()
    users, hosts = book["datasets"]["cert_r52"]["subject_id"], book["datasets"]["cert_r52"]["host_id"]
    unseen_codes = {users.index(u) for u in splits.unseen_users}
    purge = bool(config.get("training", {}).get("purge_train_malicious", False))
    mask = (
        (table["timestamp"] >= "2010-01-01") & (table["timestamp"] < "2010-11-01")
        & (table["action_canonical"] == book["enums"]["action_canonical"].index("Logon"))
        & (table["subject_role_tier"] != book["enums"]["subject_role_tier"].index("ITAdmin"))
        & ~table["subject_id"].isin(unseen_codes)
    )
    if purge:
        mask &= ~table["eval_is_malicious_event"]
    rows = table[mask]
    counts = rows.groupby(["host_id", "subject_id"]).size().rename("n").reset_index()
    counts["share"] = counts["n"] / counts.groupby("host_id")["n"].transform("sum")
    top = counts[counts["share"] >= 0.60].sort_values(["share", "n"], ascending=False).drop_duplicates("host_id")
    expected = {hosts[h]: users[u] for h, u in zip(top["host_id"], top["subject_id"])}
    assert expected == owner


def test_real_data_point_in_time_ldap() -> None:
    """Later LDAP state is never attributed to earlier events."""
    from zt_engine.etl.build_parquet import load_canonical

    need(CERT_FULL)
    ldap_dir = RAW / "cert_r5.2" / "LDAP"
    if not ldap_dir.exists():
        pytest.skip("raw LDAP snapshots not available")
    frames, name_to_id = [], {}
    for path in sorted(ldap_dir.glob("*.csv")):
        year, month = (int(p) for p in path.stem.split("-"))
        snap = pd.read_csv(path, dtype=str).fillna("")
        name_to_id.update(dict(zip(snap["employee_name"], snap["user_id"])))
        snap["month_idx"] = year * 12 + month
        frames.append(snap[["month_idx", "user_id", "role", "supervisor"]])
    ldap = pd.concat(frames, ignore_index=True)
    df = load_canonical(CERT_FULL, VOCAB)
    month = (df["timestamp"].dt.year * 12 + df["timestamp"].dt.month).rename("month_idx")

    # (a) `subject_ldap_active` is exactly "on the roster of the event's own month".
    roster = pd.MultiIndex.from_frame(ldap.drop_duplicates(["user_id", "month_idx"])[["user_id", "month_idx"]])
    on_roster = pd.MultiIndex.from_frame(pd.DataFrame({"user_id": df["subject_id"].astype(str), "month_idx": month})).isin(roster)
    assert (on_roster == df["subject_ldap_active"].to_numpy()).all()

    # (b) nobody is flagged "left the company" before their last roster month.
    last = ldap.groupby("user_id")["month_idx"].max()
    inactive = ~df["subject_ldap_active"].to_numpy()
    assert inactive.any()
    assert (month[inactive].to_numpy() > last.reindex(df["subject_id"].astype(str)[inactive]).to_numpy()).all()

    # (c) the supervisor of an event is the one in force during that event's month.
    changed = ldap.drop_duplicates(["user_id", "supervisor"]).groupby("user_id").size()
    changed = changed[changed > 1].index
    assert len(changed) >= 1
    for user in list(changed)[:3]:
        rows = df[df["subject_id"].astype(str) == user].sort_values("timestamp")
        snap = ldap[ldap["user_id"] == user].drop_duplicates("month_idx").sort_values("month_idx")
        months = rows["timestamp"].dt.year * 12 + rows["timestamp"].dt.month
        expected = [
            (snap.loc[snap["month_idx"] <= m, "supervisor"].iloc[-1] if (snap["month_idx"] <= m).any() else snap["supervisor"].iloc[0])
            for m in months
        ]
        truth = [name_to_id.get(name, "") for name in expected]
        assert (rows["subject_supervisor_id"].astype(str).to_numpy() == np.array(truth, dtype=object)).all(), user


def test_parquet_size_and_schema_contract() -> None:
    """Verify canonical 12-field schema and exported Parquet footprint <= 150 MB."""
    assert len(CANONICAL_FIELDS) == 12
    need(CERT_FULL), need(CERT_MVP), need(SPEDIA), need(VOCAB)
    import pyarrow.parquet as pq

    book = vocab()
    for path, key, limit_mb in ((CERT_FULL, "cert_r52", 120.0), (CERT_MVP, "cert_r52", 120.0), (SPEDIA, "spedia", 10.0)):
        names = set(pq.read_schema(path).names)
        assert set(CANONICAL_FIELDS) <= names, path.name
        assert not names & FORBIDDEN_RAW_COLUMNS, path.name
        assert names - set(CANONICAL_FIELDS), path.name  # eval_* + context columns live next to the 12
        # Every ground-truth column lives under the `eval_` namespace, and nothing else does.
        assert {c for c in names if c.startswith("eval_")} == {c for c in names if c in _eval_columns(key)}
        text = json.dumps(book["datasets"][key]) + json.dumps(book["enums"])
        assert "atacante" not in text and "_simulation" not in text
        for word in ("wikileaks", "dropbox", "keylogger"):
            assert word not in text.lower()
        size_mb = path.stat().st_size / (1024 * 1024)
        assert size_mb <= limit_mb, f"{path.name}: {size_mb:.1f} MB"
        assert pq.read_metadata(path).num_rows > 0
    total_mb = (CERT_FULL.stat().st_size + SPEDIA.stat().st_size) / (1024 * 1024)
    assert total_mb <= 150.0, f"CERT full + SPEDIA = {total_mb:.1f} MB"
    assert (CERT_FULL.stat().st_size + CERT_MVP.stat().st_size + SPEDIA.stat().st_size) / (1024 * 1024) < 150.0

    # The anonymization order must not encode the attacker / simulation prefixes.
    anon = json.loads((PROCESSED / "spedia_host_anon_map_EVAL_ONLY.json").read_text(encoding="utf-8"))["agent_name_to_host_id"]
    assert set(anon.values()) == set(book["datasets"]["spedia"]["host_id"])
    assert all(re.fullmatch(r"SPEDIA_H\d{3}", h) for h in anon.values())
    numbers = np.array(sorted(int(host[-3:]) for name, host in anon.items() if name.startswith("atacante")))
    ranks = numbers / len(anon)
    assert 0.25 < ranks.mean() < 0.75  # attacker hosts are spread over the numbering space

    # CERT leaves `is_own_host` unfitted at ETL time; `splits.py` injects it from the train split.
    assert pq.read_table(CERT_FULL, columns=["is_own_host"]).to_pandas()["is_own_host"].isna().all()
    audit = json.loads(need(PROCESSED / "etl_audit_report.json").read_text(encoding="utf-8"))
    assert audit["total_size_mb"] <= 150.0
    assert audit["datasets"]["cert_r52_mvp300"]["selected_users"]["total"] == 300
    assert audit["datasets"]["cert_r52_mvp300"]["selected_users"]["insiders"] == 99


def _eval_columns(key: str) -> set[str]:
    cert = {"eval_is_malicious_event", "eval_is_insider_window", "eval_scenario_id", "eval_is_decoy_hit", "eval_is_sup_pc", "eval_is_itadmin"}
    spedia = {
        "eval_is_simulation", "eval_is_attacker_host", "eval_wazuh_level", "eval_is_high_risk_cmd",
        "eval_is_system_tamper", "eval_high_conf_malicious", "eval_all_alert_ge7",
    }
    return cert if key == "cert_r52" else spedia


def test_etl_labels_match_official_answers() -> None:
    need(CERT_FULL)
    import pyarrow.parquet as pq

    answers = RAW / "cert_r5.2" / "answers"
    if not answers.exists():
        pytest.skip("raw answers not available")
    ids: set[str] = set()
    for scenario in (1, 2, 3, 4):
        for path in sorted((answers / f"r5.2-{scenario}").glob("*.csv")):
            events = pd.read_csv(path, header=None, usecols=[0, 1], dtype=str)
            ids.update(events.loc[events[0].isin(["logon", "device", "file"]), 1].str.strip("{} "))
    df = pq.read_table(CERT_FULL, columns=["eval_is_malicious_event", "eval_scenario_id"]).to_pandas()
    assert int(df["eval_is_malicious_event"].sum()) == len(ids)
    assert set(df.loc[df["eval_is_malicious_event"], "eval_scenario_id"].unique()) == {1, 2, 3, 4}
    # Two label protocols coexist: exact malicious events are a subset of ... neither contains the other.
    both = pq.read_table(CERT_FULL, columns=["eval_is_malicious_event", "eval_is_insider_window"]).to_pandas()
    assert int(both["eval_is_malicious_event"].sum()) < int(both["eval_is_insider_window"].sum())


def test_spedia_host_anonymity_and_label_separation() -> None:
    need(SPEDIA)
    import pyarrow.parquet as pq

    frame = pq.read_table(SPEDIA).to_pandas()
    book = vocab()
    for col in ("subject_role_tier", "subject_domain", "action_canonical"):
        assert frame[col].min() >= 0 and frame[col].max() < len(book["enums"][col])
    users = np.asarray(book["datasets"]["spedia"]["subject_id"], dtype=object)
    subjects = users[frame["subject_id"].to_numpy()]
    assert not any("(uid=" in u for u in subjects)
    unknown = [u for u in subjects if u.startswith("unknown_")]
    assert unknown and all(re.fullmatch(r"unknown_SPEDIA_H\d{3}", u) for u in unknown)
    assert all(re.fullmatch(r"SPEDIA_H\d{3}", h) for h in np.asarray(book["datasets"]["spedia"]["host_id"])[frame["host_id"].to_numpy()])
    # `atacante` rows are positives under the high-confidence protocol; Level >= 7 is its own protocol.
    assert frame.loc[frame["eval_is_attacker_host"], "eval_high_conf_malicious"].all()
    assert (frame["eval_high_conf_malicious"] <= (frame["eval_is_attacker_host"] | (frame["eval_wazuh_level"] >= 7))).all()
    # The alert channel is the normalized level (M2 only) and is never the raw level itself.
    assert frame["device_alert_level"].between(0.0, 1.0).all()
    assert not np.array_equal(frame["device_alert_level"].to_numpy(), frame["eval_wazuh_level"].to_numpy())


# --------------------------------------------------------------------------- fusion / policy / PEP
def test_fusion_hard_gate_is_non_compensatory() -> None:
    from zt_engine.engine.fusion import fuse_frame_scores, fuse_model_scores
    from zt_engine.models.base import FrameScores, ModelScore

    perfect = {name: ModelScore(1.0, 1.0, [], name) for name in MODELS}
    clean = fuse_model_scores(perfect)
    assert clean.trust_score == pytest.approx(1.0) and not clean.hard_gated and clean.uncertainty == pytest.approx(0.0)
    for gate in ("m1_identity", "m2_device", "m4_permission"):
        gated = fuse_model_scores(perfect, hard_gate_flags={gate: True})
        assert gated.trust_score == 0.0 and gated.hard_gated and gate in (gated.gate_reason or "")
    # Low trust in one model is not a veto by itself; it is weighed against the others ...
    weak = dict(perfect, m3_behavior=ModelScore(0.0, 1.0, [], "m3_behavior"))
    assert 0.0 < fuse_model_scores(weak).trust_score < 1.0
    # ... and confidence scales how much a model contributes.
    sure = dict(perfect, m2_device=ModelScore(0.0, 1.0, [], "m2_device"))
    unsure = dict(perfect, m2_device=ModelScore(0.0, 0.1, [], "m2_device"))
    assert fuse_model_scores(sure).trust_score < fuse_model_scores(unsure).trust_score

    n = 3
    frame = {name: FrameScores(np.ones(n), np.ones(n), np.zeros(n, dtype=bool), [[] for _ in range(n)]) for name in MODELS}
    fused = fuse_frame_scores(frame)
    assert np.allclose(fused["trust_fused"], 1.0) and not fused["hard_gated"].any()
    gated = fuse_frame_scores(frame, gate_mask=np.array([False, True, False]))
    assert gated["trust_fused"].tolist()[:2] == [1.0, 0.0] and gated["hard_gated"].tolist() == [False, True, False]


def test_hard_gates_are_explicit_rules_with_zero_score() -> None:
    from zt_engine.engine.gates import ALL_HARD_GATES, GATE_ADMIN_SUP_HOST, GATE_FOREIGN_HOST, compute_hard_gates
    from zt_engine.models.base import FrameScores

    n = 4
    frame = pd.DataFrame(
        {
            "subject_role_tier": ["Engineer", "Engineer", "ITAdmin", "Engineer"],
            "action_canonical": ["File_Read", "Logon", "File_Write", "File_Read"],
            "host_class": [3, 3, 3, 1],
            "is_off_hours": [False, False, True, True],
            "is_sup_host": [False, False, True, False],
            "asset_sensitivity": [1, 1, 1, 1],
        }
    )
    scores = {
        name: FrameScores(np.ones(n), np.ones(n), np.zeros(n, dtype=bool), [[] for _ in range(n)])
        for name in MODELS
    }
    report = compute_hard_gates(frame, scores, enabled=(GATE_FOREIGN_HOST,))
    assert report.mask.tolist() == [True, False, False, False] and report.reason[0] == GATE_FOREIGN_HOST
    everything = compute_hard_gates(frame, scores)
    assert everything.reason.tolist() == [GATE_FOREIGN_HOST, "", GATE_ADMIN_SUP_HOST, ""]  # a logon alone is not a data access
    assert {GATE_FOREIGN_HOST, GATE_ADMIN_SUP_HOST} <= set(ALL_HARD_GATES)
    none = compute_hard_gates(frame, scores, enabled=())
    assert not none.mask.any() and (none.reason == "").all()


def test_policy_fail_close_and_safety_guards() -> None:
    from zt_engine.engine.fusion import FusedTrustResult
    from zt_engine.engine.mock_pep import DecisionAction
    from zt_engine.engine.policy_sazt import SAZTPolicyEngine

    policy = SAZTPolicyEngine()
    trusted = FusedTrustResult(0.95, 0.0, False)
    risky = FusedTrustResult(0.10, 0.0, False)
    gated = FusedTrustResult(0.0, 0.0, True, "GATE_X")
    c1_read = {"asset_sensitivity": 1, "action_canonical": "File_Read", "asset_id": "doc", "host_class": 1, "exfil_channel_flag": False}
    assert policy.evaluate(trusted, c1_read) is DecisionAction.ALLOW
    assert policy.evaluate(FusedTrustResult(0.85, 0.0, False), c1_read) is DecisionAction.MASK
    assert policy.evaluate(risky, c1_read) is DecisionAction.STEP_UP_AUTH  # read-only on the own terminal
    assert policy.evaluate(gated, c1_read) is DecisionAction.BLOCK  # a hard gate is never softened
    write = {"asset_sensitivity": 1, "action_canonical": "File_Write", "asset_id": "doc", "host_class": 1, "exfil_channel_flag": False}
    assert policy.evaluate(risky, write) is DecisionAction.BLOCK
    export = {"asset_sensitivity": 1, "action_canonical": "File_Read", "asset_id": "doc", "host_class": 1, "exfil_channel_flag": True}
    assert policy.evaluate(risky, export) is DecisionAction.BLOCK
    elsewhere = dict(c1_read, host_class=3)
    assert policy.evaluate(risky, elsewhere) is DecisionAction.BLOCK  # not the own terminal
    operator = {"asset_sensitivity": 2, "action_canonical": "File_Read", "asset_id": "x", "subject_role_tier": "LineWorker", "host_class": 1}
    assert policy.evaluate(risky, operator) is DecisionAction.STEP_UP_AUTH  # never stop the line
    # Engine timeout: c1 and privileged operations fail closed; own-HMI monitoring degrades safely.
    assert policy.evaluate(trusted, c1_read, engine_timeout=True) is DecisionAction.BLOCK
    assert policy.evaluate(trusted, {"asset_sensitivity": 3, "action_canonical": "File_Read", "subject_role_tier": "ITAdmin"}, engine_timeout=True) is DecisionAction.BLOCK
    assert policy.evaluate(trusted, operator, engine_timeout=True) is DecisionAction.ALLOW
    assert policy.evaluate(trusted, {"asset_sensitivity": 3, "action_canonical": "File_Read"}, engine_timeout=True) is DecisionAction.STEP_UP_AUTH

    # Vectorized path agrees with the single-event path, including "guard never overrides a gate".
    frame = pd.DataFrame(
        [dict(c1_read, subject_role_tier="Engineer"), dict(write, subject_role_tier="Engineer"),
         dict(export, subject_role_tier="Engineer"), dict(operator, exfil_channel_flag=False),
         dict(c1_read, host_class=3, subject_role_tier="Engineer")]
    )
    actions = policy.evaluate_frame(frame, np.full(5, 0.10), np.array([True, False, False, False, False]))
    assert [a.value for a in actions] == ["BLOCK", "BLOCK", "BLOCK", "STEP_UP_AUTH", "BLOCK"]
    singles = [policy.evaluate(gated if i == 0 else risky, row).value for i, row in enumerate(frame.to_dict("records"))]
    assert all(type(a) is DecisionAction for a in actions)  # numpy must not degrade the Enum to str
    assert singles == ["BLOCK", "BLOCK", "BLOCK", "STEP_UP_AUTH", "BLOCK"]


def test_policy_guard_is_asset_name_agnostic_and_switchable() -> None:
    """The SA-ZT guard looks at the shape of the request only and can be switched off entirely."""
    import inspect

    from zt_engine.engine.fusion import FusedTrustResult
    from zt_engine.engine.mock_pep import DecisionAction
    from zt_engine.engine.policy_sazt import SAZTPolicyEngine

    assert "decoy" not in inspect.getsource(SAZTPolicyEngine).lower()
    policy = SAZTPolicyEngine(own_host_readonly_step_up=False)
    frame = pd.DataFrame(
        {
            "asset_sensitivity": [1, 1, 1], "action_canonical": ["File_Read"] * 3, "asset_id": ["decoy|doc", "x", "y"],
            "exfil_channel_flag": [False, False, False], "host_class": [1, 1, 4], "subject_role_tier": ["Engineer"] * 3,
        }
    )
    off = policy.evaluate_frame(frame, np.full(3, 0.10), np.zeros(3, dtype=bool))
    assert [a.value for a in off] == ["BLOCK"] * 3  # pure threshold: asset names are irrelevant
    policy.own_host_readonly_step_up = True
    on = policy.evaluate_frame(frame, np.full(3, 0.10), np.array([False, True, False]))
    assert [a.value for a in on] == ["STEP_UP_AUTH", "BLOCK", "BLOCK"]  # own read-only softened, a gate is kept
    assert policy.evaluate(FusedTrustResult(0.10, 0.0, False), {"action_canonical": "File_Read", "host_class": 1}) is DecisionAction.STEP_UP_AUTH


def test_colab_config_has_every_key_the_pipeline_reads() -> None:
    from zt_engine.models.m3_behavior import resolve_device
    from zt_engine.pipeline import load_config


    for name in ("mvp_local_cpu.yaml", "colab_t4_full.yaml"):
        config = load_config(ROOT / "configs" / name)
        proc = config["processed_data"]
        for key in ("cert_parquet", "spedia_parquet", "vocab_maps_json", "etl_audit_json"):
            assert proc[key], (name, key)
        full = proc.get("cert_full_parquet", proc["cert_parquet"])  # the lookup the pipeline performs
        assert full.endswith(".parquet")
        assert all(len(config["split"][key]) == 2 for key in ("train", "val", "test"))
        assert config["outputs"]["dir"] and config["outputs"]["checkpoints_dir"]
        assert {"training", "policy", "hard_gates", "calibration", "zero_shot", "context"} <= set(config)
        assert isinstance(config["training"]["purge_train_malicious"], bool)
    colab = load_config(ROOT / "configs" / "colab_t4_full.yaml")
    assert colab["project"]["device"] == "auto" and colab["processed_data"]["cert_full_parquet"]
    assert str(resolve_device("auto")) in ("cpu", "cuda")


def _pipeline_ready(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the canonical columns the five models read to a minimal split-only frame."""
    return frame.assign(device_alert_level=0.0, exfil_channel_flag=False, asset_id="host_access", usb_mounted=False)


def _small_config() -> dict:
    from zt_engine.pipeline import load_config

    config = json.loads(json.dumps(load_config(ROOT / "configs" / "mvp_local_cpu.yaml")))
    config["models"]["m3_behavior"].update({"epochs": 1, "batch_size": 16, "steps_per_epoch": 8, "samples_per_epoch": None, "window_size": 8, "hidden_dim": 8})
    return config


def test_m3_is_fitted_on_the_train_partition_only() -> None:
    """Even with the non-causal ablation switch no validation step can enter the M3 loss."""
    import zt_engine.pipeline as pipeline_module
    from zt_engine.models.m3_behavior import M3TrainData

    seen: dict = {}
    original = pipeline_module.BehaviorTrustModel.fit

    def spy(self, train_data: M3TrainData, **kwargs):
        seen["frame"], seen["mask"] = train_data.df, train_data.loss_mask
        return original(self, train_data, **kwargs)

    pipeline_module.BehaviorTrustModel.fit = spy
    try:
        prepared = pipeline_module.prepare_cert(_pipeline_ready(_tiny_org_frame()), _small_config())
        pipeline_module.TrustPipeline(_small_config()).fit(prepared)
    finally:
        pipeline_module.BehaviorTrustModel.fit = original
    fitted = seen["frame"]
    assert len(fitted) == len(prepared.splits.train) < len(prepared.ctx)
    assert fitted["timestamp"].max() < pd.Timestamp("2010-11-01")  # the train period only
    assert seen["mask"].shape == (len(fitted),)


def test_purge_switch_closes_the_answer_keys_everywhere() -> None:
    """One switch drives the split fitters and the model fitters alike."""
    from zt_engine.data.splits import fit_train_only_artifacts
    from zt_engine.models.base import normal_event_mask, set_purge_train_malicious

    rows = []
    for user, count in (("A", 2), ("B", 6)):  # B floods PC-1 during training
        rows += [{"timestamp": pd.Timestamp("2010-02-01") + pd.Timedelta(hours=i), "subject_id": user, "host_id": "PC-1",
                  "subject_role_tier": "Engineer", "subject_domain": "D", "action_canonical": "Logon",
                  "subject_supervisor_id": "", "eval_is_malicious_event": user == "B", "eval_is_insider_window": user == "B"}
                 for i in range(count)]
    train = pd.DataFrame(rows)
    train.attrs["split"] = "train"
    try:
        set_purge_train_malicious(True)
        assert not normal_event_mask(train)[2:].any()  # B's answer-keyed rows are excluded
        purged = fit_train_only_artifacts(train)["owner_pc_map"]
        set_purge_train_malicious(False)
        assert normal_event_mask(train).all()
        unsupervised = fit_train_only_artifacts(train)["owner_pc_map"]
    finally:
        set_purge_train_malicious(True)
    assert purged == {"PC-1": "A"} and unsupervised == {"PC-1": "B"}
    assert normal_event_mask(train.drop(columns=["eval_is_malicious_event", "eval_is_insider_window"])).all()


def test_host_trailing_window_shares_are_exact() -> None:
    """First 25 events of a host shared by two users: exact trailing-window shares, no off-by-one."""
    from zt_engine.data.splits import _causal_host_relations

    rows = [
        {"timestamp": pd.Timestamp("2010-01-01") + pd.Timedelta(hours=i), "subject_id": "A" if i % 2 == 0 else "B",
         "host_id": "PC-1", "subject_supervisor_id": ""}
        for i in range(25)
    ]
    rel = _causal_host_relations(pd.DataFrame(rows))
    for i in range(25):
        before = ((i + 1) // 2 if i % 2 == 0 else i // 2)  # the actor's earlier events
        assert rel["own_share"][i] == pytest.approx(before / i if i else 0.0)
    # A single-user host: every event after the first has share exactly 1. An off-by-one on the
    # lower bound would drop the host's very first event and give (i - 1) / i instead.
    solo = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2010-01-01") + pd.Timedelta(hours=i) for i in range(5)],
            "subject_id": "A", "host_id": "PC-9", "subject_supervisor_id": "",
        }
    )
    assert _causal_host_relations(solo)["own_share"].tolist() == [0.0, 1.0, 1.0, 1.0, 1.0]


def test_spedia_cross_domain_flag_is_causal_and_aligned() -> None:
    from zt_engine.etl.build_parquet import load_canonical
    from zt_engine.etl.spedia_adapter import causal_home_domain_differs

    # Synthetic multi-domain stream: A stays home, B moves and comes back; ties go to the current domain.
    stream = pd.DataFrame(
        {"subject_id": ["A"] * 4 + ["B"] * 9, "domain": ["d1"] * 4 + ["d1", "d1", "d1", "d2", "d2", "d1", "d1", "d3", "d3"]}
    )
    flag = causal_home_domain_differs(stream["subject_id"], stream["domain"])
    assert flag[:4].tolist() == [False] * 4  # never "cross" while the history is all one domain
    assert flag[4:].tolist() == [False, False, False, True, True, False, False, True, True]
    truncated = causal_home_domain_differs(stream["subject_id"][:8], stream["domain"][:8])
    assert truncated.tolist() == flag[:8].tolist()  # strictly causal: the future changes nothing
    switching = pd.DataFrame({"subject_id": ["B"] * 6, "domain": ["d1", "d2", "d1", "d2", "d2", "d1"]})
    # d1,d2 | d1,d2,d2 | d1 : steps 2 and 4 are exact ties in the history -> the current domain wins
    assert causal_home_domain_differs(switching["subject_id"], switching["domain"]).tolist() == [False, True, False, True, False, True]

    need(SPEDIA)
    sp = load_canonical(SPEDIA, VOCAB, dataset_key="spedia")
    non_admin = sp["subject_role_tier"].astype(str).ne("ITAdmin").to_numpy()
    tamper = sp["eval_is_system_tamper"].to_numpy() & non_admin
    assert tamper.sum() > 0
    assert sp.loc[tamper, "cross_domain_flag"].all()  # every non-admin system tamper is cross-domain
    assert 0 < int(sp["cross_domain_flag"].sum()) < len(sp)  # neither constant nor everywhere


def _scored_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Minimal scored frame (the columns the ablation helpers read) with separable signal in M5."""
    from zt_engine.engine.mock_pep import DecisionAction
    from zt_engine.pipeline import TRUST_COLUMNS

    rng = np.random.RandomState(seed)
    y = rng.rand(n) < 0.1
    frame = pd.DataFrame(
        {
            "subject_id": "u", "subject_role_tier": "Engineer", "action_canonical": "File_Read", "asset_id": "a",
            "asset_sensitivity": 3, "exfil_channel_flag": False, "host_class": 1, "is_off_hours": False, "is_sup_host": False,
            "eval_is_malicious_event": y, "eval_is_insider_window": y, "eval_is_decoy_hit": rng.rand(n) < 0.2,
            "eval_is_simulation": ~y, "eval_is_attacker_host": y & (rng.rand(n) < 0.5),
            "eval_is_high_risk_cmd": y & (rng.rand(n) < 0.5), "eval_is_system_tamper": y & (rng.rand(n) < 0.5),
            "decision": [DecisionAction.ALLOW] * n,
        }
    )
    for i, col in enumerate(TRUST_COLUMNS):
        frame[col] = np.clip(1.0 - (y * 0.8 if i == 4 else 0.0) - rng.rand(n) * 0.1, 0.0, 1.0)  # only M5 is informative
        frame[f"conf_m{i + 1}"], frame[f"gate_m{i + 1}"] = 1.0, False
    frame["m3_nll_ratio"] = 1.0 - frame["trust_m3"]
    frame["trust_ungated"] = frame[list(TRUST_COLUMNS)].mean(axis=1)
    frame["hard_gated"] = False
    frame["risk_rank"] = 1.0 - frame["trust_ungated"]
    return frame


def test_ablation_tables_run_on_a_scored_frame() -> None:
    """The ablation helpers only consume per-model scores: no refit, no policy, no asset names."""
    from zt_engine.pipeline import decoy_subset_ablation, module_ablation, spedia_without_m2
    from zt_engine.engine.gates import ALL_HARD_GATES

    frame = _scored_frame()
    table_a = module_ablation(frame)
    assert set(table_a) == {"m1_identity", "m2_device", "m3_behavior", "m4_permission", "m5_context", "Fusion_noGate", "HardGates_only", "Full_System"}
    assert table_a["m5_context"]["roc_auc"] > 0.9 and table_a["m1_identity"]["roc_auc"] < 0.8
    assert table_a["HardGates_only"]["recall_at_fpr_0.05"] == 0.0  # nothing is gated in this frame
    decoy = decoy_subset_ablation(frame)
    assert decoy["events"] == int(frame["eval_is_decoy_hit"].sum()) and decoy["malicious"] + decoy["benign"] == decoy["events"]
    table_c = spedia_without_m2(frame, ALL_HARD_GATES)
    assert set(table_c["without_m2"]) == {"attacker_host", "high_risk_command", "system_tamper", "any_independent_label"}
    assert table_c["without_m2"]["any_independent_label"]["roc_auc"] > 0.9  # M5 carries the signal, M2 is gone


def test_banded_graph_equals_the_dense_causal_reference() -> None:
    """The O(L * window) graph aggregation is the dense lower-triangular adjacency, not an approximation."""
    import torch

    from zt_engine.models.m3_behavior import CausalDualGCNGRU

    torch.manual_seed(0)
    net = CausalDualGCNGRU(n_domains=4, n_assets=6, n_actions=5, hidden_dim=12, gcn_dim=8).eval()
    b, length = 3, 40
    x = torch.randn(b, length, 12)
    host = torch.randint(0, 3, (b, length))
    asset = torch.randint(0, 4, (b, length))
    valid = torch.ones(b, length)
    valid[0, 30:] = 0.0  # a padded tail must never leak into a real row
    host = host.masked_fill(valid == 0, -1)
    with torch.no_grad():
        fast = net.node_features(x, host, asset, valid)
        reference = net._node_features_dense(x, host, asset, valid)
    # Only real rows are defined: a fully padded row has no neighbours at all.
    real = valid > 0.5
    assert torch.allclose(fast[real], reference[real], atol=1e-5), float((fast - reference)[real].abs().max())
    assert torch.isfinite(fast).all()
    # Causality of the banded form on its own: a change at step t leaves every step <= t untouched.
    x2 = x.clone()
    x2[:, 20:] = torch.randn_like(x2[:, 20:])
    host2, asset2 = host.clone(), asset.clone()
    host2[:, 25:] = torch.randint(0, 3, (b, length - 25))
    with torch.no_grad():
        changed = net.node_features(x2, host2, asset2, valid)
    assert torch.allclose(changed[:, :20], fast[:, :20], atol=1e-6)
    assert not torch.allclose(changed[:, 21:], fast[:, 21:])


def test_online_single_request_path_matches_the_batch_path() -> None:
    """The fast path (no pandas, incremental M3 state) reproduces the batch scores and decisions."""
    import zt_engine.pipeline as pipeline_module
    from zt_engine.online import MODEL_NAMES, OnlineScorer
    from zt_engine.pipeline import online_consistency

    frame = _pipeline_ready(_tiny_org_frame())
    rng = np.random.RandomState(0)
    prepared = pipeline_module.prepare_cert(frame, _small_config())
    pipe = pipeline_module.TrustPipeline(_small_config()).fit(prepared)
    scored = pipe.score(prepared.ctx.reset_index(drop=True), reuse_ctx=True)  # batch, row labels 0..n-1
    ctx = prepared.ctx.reset_index(drop=True).sort_values("timestamp", kind="stable")  # chronological, labels kept
    fresh = OnlineScorer(pipe)
    online = {label: fresh.submit(row) for label, row in ctx.iterrows()}
    report = online_consistency(online, scored)
    for name in (*MODEL_NAMES, "fused"):
        assert report[f"max_abs_diff_{name}"] < 1e-5, report
    assert report["decision_mismatches"] == 0
    # ... and the incremental state is causal: a fresh scorer fed only the past gives the same answer.
    first = ctx.iloc[15]
    subject = str(first["subject_id"])
    past = ctx[(ctx["subject_id"].astype(str) == subject) & (ctx["timestamp"] < first["timestamp"])]
    scorer = OnlineScorer(pipe)
    scorer.replay(past)
    # `learn=False` scores identically without mutating the subject's cached state.
    probe = scorer.submit(first, learn=False)
    live = scorer.submit(first, learn=True)
    assert abs(probe["fused"].trust_score - live["fused"].trust_score) < 1e-12
    assert abs(live["fused"].trust_score - float(scored.loc[first.name, "trust_fused"])) < 1e-5


def test_m2_is_pure_device_channel_and_idle_confidences_are_low() -> None:
    """M2 must not penalize general host_class on non-USB events; M1/M2 stay low-confidence when idle."""
    from zt_engine.models.m1_identity import IdentityTrustModel
    from zt_engine.models.m2_device import DeviceTrustModel

    train = pd.DataFrame(
        {
            "subject_id": ["U1"] * 25 + ["U2"] * 25,
            "subject_role_tier": ["Engineer"] * 50,
            "action_canonical": ["Logon"] * 50,
            "subject_ldap_active": [True] * 50,
            "session_user_mismatch": [False] * 50,
            "usb_mounted": [True] * 25 + [False] * 25,
            "device_alert_level": [0.0] * 50,
            "host_class": [1] * 50,
            "is_off_hours": [False] * 50,
            "removable_exe_write": [False] * 50,
        }
    )
    m1 = IdentityTrustModel().fit(train)
    m2 = DeviceTrustModel().fit(train)
    probe = pd.DataFrame(
        {
            "subject_id": ["U1", "U1", "U1", "U2", "U1"],
            "subject_role_tier": ["Engineer"] * 5,
            "action_canonical": ["File_Read", "File_Read", "Device_Event", "Device_Event", "Cmd_Exec"],
            "subject_ldap_active": [True, True, True, True, True],
            "ldap_absent_streak": [0, 0, 0, 0, 0],
            "session_user_mismatch": [False, False, False, False, True],
            "usb_mounted": [False, False, True, True, False],
            "device_alert_level": [0.0, 0.0, 0.0, 0.0, 0.9],
            "host_class": [1, 3, 1, 1, 1],
            "is_off_hours": [False, False, True, False, False],
            "removable_exe_write": [False, False, False, False, False],
        }
    )
    s1 = m1.score_frame(probe)
    s2 = m2.score_frame(probe)
    # Row 0 (own) vs Row 1 (host_class=3, no USB, no Wazuh): M2 must treat both identically with low confidence.
    assert s2.trust[0] == pytest.approx(s2.trust[1]) and s2.confidence[1] <= 0.25
    # Idle M1 stays low-confidence; anomalous M1 (row 4 mismatch) raises confidence to 0.90.
    assert s1.confidence[0] <= 0.30 and s1.confidence[4] >= 0.85
    # Off-hours USB by habitual user (row 2), unusual USB user (row 3), and Wazuh alert (row 4) are high-confidence risks.
    assert s2.trust[2] <= 0.40 and s2.confidence[2] >= 0.85
    assert s2.trust[3] <= 0.50 and s2.confidence[3] >= 0.85
    assert s2.trust[4] == pytest.approx(0.10) and s2.confidence[4] >= 0.85


def test_hard_gate_row_function_matches_the_vectorized_rules() -> None:
    import random

    from zt_engine.engine.gates import ALL_HARD_GATES, compute_hard_gates, hard_gate_for_row
    from zt_engine.models.base import FrameScores

    rng = random.Random(0)
    n = 300
    frame = pd.DataFrame(
        {
            "subject_role_tier": [rng.choice(["Engineer", "ITAdmin", "LineWorker"]) for _ in range(n)],
            "action_canonical": [rng.choice(["File_Read", "File_Write", "Logon", "Device_Event"]) for _ in range(n)],
            "host_class": [rng.choice([0, 1, 2, 3, 4]) for _ in range(n)],
            "is_off_hours": [rng.random() < 0.5 for _ in range(n)],
            "is_sup_host": [rng.random() < 0.3 for _ in range(n)],
            "asset_sensitivity": [rng.choice([1, 2, 3]) for _ in range(n)],
        }
    )
    gates = {name: np.array([rng.random() < 0.1 for _ in range(n)]) for name in ("m1_identity", "m2_device")}
    scores = {
        name: FrameScores(np.ones(n), np.ones(n), gates.get(name, np.zeros(n, dtype=bool)), [[] for _ in range(n)])
        for name in MODELS
    }
    vector = compute_hard_gates(frame, scores, enabled=ALL_HARD_GATES).reason
    for enabled in (ALL_HARD_GATES, ("GATE_FOREIGN_DEDICATED_HOST_DATA_ACCESS",), ()):
        rows = [hard_gate_for_row(frame.iloc[i].to_dict(), {k: bool(v[i]) for k, v in gates.items()}, enabled=enabled) for i in range(n)]
        expected = compute_hard_gates(frame, scores, enabled=enabled).reason
        assert rows == list(expected)


def test_fast_isolation_forest_scorer_equals_sklearn() -> None:
    """The vectorized forest walk is `IsolationForest.score_samples` to floating-point precision."""
    from sklearn.ensemble import IsolationForest

    from zt_engine.models.m5_context import ContextTrustModel

    rng = np.random.RandomState(0)
    x = rng.rand(3000, 8).astype(np.float32)
    x[:, 2] = rng.rand(3000) < 0.3
    x[:50] = 0.0  # ties on thresholds must be resolved exactly like sklearn does
    forest = IsolationForest(n_estimators=100, random_state=42, n_jobs=1).fit(x)
    model = ContextTrustModel()
    model.isolation_forest = forest
    model._pack_forest()
    assert np.abs(model.forest_scores(x) - forest.score_samples(x)).max() < 1e-12
    assert np.abs(model.forest_scores(x[:1]) - forest.score_samples(x[:1])).max() < 1e-12  # the single-request case


def test_policy_thresholds_are_quantiles_of_benign_scores() -> None:
    from zt_engine.engine.policy_sazt import SAZTPolicyEngine
    from zt_engine.eval.metrics import calibrate_threshold

    rng = np.random.RandomState(0)
    benign = rng.rand(10_000) ** 3
    assert calibrate_threshold(benign, 0.01) == pytest.approx(np.quantile(benign, 0.99), abs=1e-9)
    assert calibrate_threshold(np.array([]), 0.01) == 1.0
    policy = SAZTPolicyEngine(block_trust=0.6, step_up_trust=0.8)
    frame = pd.DataFrame(
        {
            "asset_sensitivity": [3] * 4, "action_canonical": ["File_Read"] * 4, "asset_id": ["x"] * 4,
            "exfil_channel_flag": [False] * 4, "host_class": [3] * 4, "subject_role_tier": ["Engineer"] * 4,
        }
    )
    out = policy.evaluate_frame(frame, np.array([0.59, 0.61, 0.81, 0.99]), np.zeros(4, dtype=bool))
    assert [a.value for a in out] == ["BLOCK", "STEP_UP_AUTH", "ALLOW", "ALLOW"]


def test_mock_pep_mode1_fallback_and_label_upgrade() -> None:
    from zt_engine.engine.mock_pep import DecisionAction, MockDualLayerPEP, PEPMode

    gateway_only = MockDualLayerPEP(PEPMode.MODE1_GATEWAY_ONLY, default_ttl_sec=300)
    dual = MockDualLayerPEP(PEPMode.MODE2_DUAL_LAYER, default_ttl_sec=300)

    # Field-level masking is beyond a T02 gateway: it must never degrade into a silent allow.
    c1 = gateway_only.enforce("u1", "asset_c1", DecisionAction.MASK, asset_sensitivity=1)
    assert c1.fallback_triggered and c1.executed_action is DecisionAction.BLOCK
    c2 = gateway_only.enforce("u2", "asset_c2", DecisionAction.MASK, asset_sensitivity=2)
    assert c2.fallback_triggered and c2.executed_action is DecisionAction.STEP_UP_AUTH
    assert gateway_only.enforce("u2", "a", DecisionAction.STEP_UP_AUTH, asset_sensitivity=2).executed_action is DecisionAction.STEP_UP_AUTH
    in_dual = dual.enforce("u1", "asset_c1", DecisionAction.MASK, asset_sensitivity=1)
    assert in_dual.executed_action is DecisionAction.MASK and not in_dual.fallback_triggered
    # A stale decision cached under the old label is never reused.
    assert not dual.enforce("u1", "asset_c1", DecisionAction.MASK, asset_sensitivity=2).cache_hit

    # High risk: T02 tears down every cached flow of the subject.
    for asset in ("a", "b"):
        gateway_only.enforce("u3", asset, DecisionAction.ALLOW, asset_sensitivity=3)
    assert gateway_only.enforce("u3", "a", DecisionAction.ALLOW, asset_sensitivity=3).cache_hit
    kill = gateway_only.enforce("u3", "c", DecisionAction.BLOCK, asset_sensitivity=3)
    assert kill.executed_action is DecisionAction.REVOKE and kill.revoked_sessions == 2
    assert not any(key[0] == "u3" for key in gateway_only.session_cache)
    expired = MockDualLayerPEP(PEPMode.MODE2_DUAL_LAYER, default_ttl_sec=10)
    expired.enforce("u", "a", DecisionAction.ALLOW, asset_sensitivity=3, now=0)
    assert not expired.enforce("u", "a", DecisionAction.ALLOW, asset_sensitivity=3, now=11).cache_hit

    # c2 -> c1 label upgrade: cached TTL entries die, in-flight sessions are revoked, and the
    # next request is re-evaluated under the new label.
    pep = MockDualLayerPEP(PEPMode.MODE2_DUAL_LAYER, default_ttl_sec=3600)
    for user in ("u1", "u2", "u3"):
        pep.enforce(user, "d4", DecisionAction.ALLOW, asset_sensitivity=2)
    pep.enforce("u9", "other", DecisionAction.ALLOW, asset_sensitivity=2)
    assert pep.invalidate_on_label_upgrade("d4", 1) == 3
    assert all(key[1] != "d4" for key in pep.session_cache) and ("u9", "other") in pep.session_cache
    assert pep.invalidation_log[-1] == {"asset_id": "d4", "new_sensitivity": 1, "revoked": 3}
    again = pep.enforce("u1", "d4", DecisionAction.MASK, asset_sensitivity=1)
    assert not again.cache_hit and again.executed_action is DecisionAction.MASK
    assert pep.enforce("u1", "d4", DecisionAction.BLOCK, asset_sensitivity=1).executed_action is DecisionAction.REVOKE
    assert pep.invalidate_on_label_upgrade("missing", 1) == 0


def test_macro_graph_cache_tracks_label_upgrades() -> None:
    from zt_engine.data.graph_builder import MacroHeterogeneousGraphCache

    graph = MacroHeterogeneousGraphCache()
    graph.update_from_events(
        pd.DataFrame(
            {
                "subject_id": ["u1"] * 3 + ["u2"],
                "host_id": ["h1", "h2", "h1", "h1"],
                "asset_id": ["d1", "d1", "d2", "d1"],
                "asset_sensitivity": [2, 2, 3, 2],
                "subject_supervisor_id": ["u2", "u2", "u2", ""],
            }
        )
    )
    graph.set_host_owners({"h1": "u1", "h2": "u2"})
    assert graph.is_own_host("u1", "h1") and graph.is_sup_host("u1", "h2") and not graph.is_own_host("u2", "h1")
    assert graph.one_hop_profile("u1") == pytest.approx({"d1": 2 / 3, "d2": 1 / 3})
    assert graph.one_hop_similarity("u1", "d1") == pytest.approx((2 / 3) / np.sqrt(5 / 9))
    version = graph.asset_version["d1"]
    assert graph.set_asset_sensitivity("d1", 1) == version + 1  # c2 -> c1 upgrade bumps the version
    assert graph.set_asset_sensitivity("d1", 1) == version + 1  # a no-op keeps the version
    assert graph.asset_sensitivity["d1"] == 1 and graph.snapshot()["assets"] == 2


def test_low_fpr_metrics_are_exact_on_known_answers() -> None:
    from zt_engine.eval.metrics import compute_industrial_false_block_rates, compute_low_fpr_metrics, operating_point_metrics

    y = np.array([0] * 1000 + [1] * 10)
    risk = np.concatenate([np.linspace(0.0, 0.5, 1000), np.linspace(0.6, 1.0, 10)])
    metrics = compute_low_fpr_metrics(y, risk)
    assert metrics["roc_auc"] == pytest.approx(1.0) and metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["recall_at_fpr_0.001"] == pytest.approx(1.0)  # one negative per thousand may sit above
    assert metrics["recall_at_fpr_0.01"] == pytest.approx(1.0)
    tied = compute_low_fpr_metrics(np.array([0, 0, 1, 1]), np.array([1.0, 0.0, 1.0, 1.0]), fpr_targets=(0.5, 0.001))
    assert tied["recall_at_fpr_0.5"] == pytest.approx(1.0) and tied["recall_at_fpr_0.001"] == pytest.approx(0.0)
    assert np.isnan(compute_low_fpr_metrics(np.zeros(5, dtype=int), np.random.RandomState(0).rand(5))["roc_auc"])
    point = operating_point_metrics(y, (risk >= 0.55).astype(float), 0.5)
    assert point["recall"] == pytest.approx(1.0) and point["fpr"] == pytest.approx(0.0) and point["precision"] == pytest.approx(1.0)

    frame = pd.DataFrame(
        {
            "subject_role_tier": ["ITAdmin", "ITAdmin", "Engineer", "Engineer", "ITAdmin"],
            "action_canonical": ["Logon", "Logon", "File_Read", "File_Read", "Logon"],
            "host_class": [3, 1, 1, 3, 4],
            "eval_is_decoy_hit": [False, False, True, False, True],
            "eval_is_malicious_event": [False, False, False, True, False],
        }
    )
    rates = compute_industrial_false_block_rates(frame, np.array([True, False, True, True, False]))
    # Cross-machine = any known relationship other than "own": rows 0 (host_class 3) and 4 (host_class 4).
    assert rates["benign_itadmin_cross_host_logon"] == {"events": 2, "blocked": 1, "false_block_rate": 0.5}
    assert rates["benign_decoy_file_hit"] == {"events": 2, "blocked": 1, "false_block_rate": 0.5}  # the attacker's hit is not "benign"
    assert rates["benign_overall"] == {"events": 4, "blocked": 2, "false_block_rate": 0.5}


def test_m2_usb_burst_baseline_is_causal_and_catches_surge() -> None:
    """Trailing 7d/24h USB counts never peek at future events, and M2 flags a habitual user's rate surge."""
    from zt_engine.data.splits import _causal_usb_trailing_counts
    from zt_engine.models.m2_device import DeviceTrustModel

    # 30 routine training days for U1: exactly 1 USB mount/day -> 7-day rolling count stabilizes at 7 (max 7).
    train_ts = pd.date_range("2010-01-01 10:00", periods=30, freq="24h")
    train = pd.DataFrame(
        {
            "timestamp": train_ts,
            "subject_id": ["U1"] * 30,
            "subject_role_tier": ["Engineer"] * 30,
            "action_canonical": ["Device_Event"] * 30,
            "usb_mounted": [True] * 30,
            "device_alert_level": [0.0] * 30,
            "host_class": [1] * 30,
            "is_off_hours": [False] * 30,
            "removable_exe_write": [False] * 30,
        }
    )
    c24, c7 = _causal_usb_trailing_counts(train)
    assert c7[0] == 1 and c7[6] == 7 and c7[29] == 7
    # Causality check: adding a massive future surge at index 20..29 must not alter counts at index < 20.
    train_mut = train.copy()
    train_mut.loc[20:, "timestamp"] = pd.Timestamp("2010-01-21 10:00") + pd.to_timedelta(np.arange(10) * 5, unit="min")
    c24_m, c7_m = _causal_usb_trailing_counts(train_mut)
    assert np.array_equal(c7[:20], c7_m[:20]) and np.array_equal(c24[:20], c24_m[:20])

    train["recent_usb_count_24h"], train["recent_usb_count_7d"] = c24, c7
    m2 = DeviceTrustModel().fit(train)
    # Probe: row 0 = routine rate (c7=6, c24=1), row 1 = daytime own-host surge (c7=14, c24=6), row 2 = paired disconnect.
    probe = pd.DataFrame(
        {
            "subject_id": ["U1", "U1", "U1"],
            "subject_role_tier": ["Engineer"] * 3,
            "action_canonical": ["Device_Event"] * 3,
            "usb_mounted": [True, True, False],
            "device_alert_level": [0.0] * 3,
            "host_class": [1, 1, 1],
            "is_off_hours": [False] * 3,
            "removable_exe_write": [False] * 3,
            "recent_usb_count_24h": [1.0, 6.0, 6.0],
            "recent_usb_count_7d": [6.0, 14.0, 14.0],
        }
    )
    scores = m2.score_frame(probe)
    assert scores.trust[0] == pytest.approx(0.95) and scores.confidence[0] <= 0.50
    assert scores.trust[1] < 0.20 and scores.confidence[1] >= 0.85
    assert scores.trust[2] == pytest.approx(scores.trust[1])  # paired disconnect also scored
    assert "m2_usb_rate_surge_vs_user_baseline" in scores.reasons[1]


def test_session_risk_accumulator_is_causal_and_matches_online() -> None:
    """U2 session accumulator is strictly causal, resets on Logoff, and matches online scalar step."""
    from zt_engine.engine.session_risk import SessionRiskAccumulator, timestamp_to_seconds

    acc = SessionRiskAccumulator(enabled=True, half_life_sec=1800.0, carry_weight=0.5, reset_gap_sec=14400.0, mild_fpr=0.05)
    acc.fit(np.linspace(0.0, 0.90, 1000))  # tau_mild ~= 0.855
    ts = [pd.Timestamp("2011-03-04 00:10:00") + pd.Timedelta(minutes=m) for m in (0, 5, 10, 15, 20, 25)]
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "subject_id": ["U1"] * 6,
            "host_id": ["PC-1"] * 6,
            "action_canonical": ["Logon", "Device_Event", "File_Read", "Logoff", "Logon", "File_Read"],
        }
    )
    ungated = np.array([0.20, 0.02, 0.12, 0.25, 0.25, 0.25])  # risk = [0.80, 0.98, 0.88, 0.75, 0.75, 0.75]
    gated = np.array([False, False, False, False, False, False])
    batch_out = acc.apply_frame(df, ungated, gated)

    # Row 2 (File_Read after high-risk Device_Event) must have lower trust than raw ungated[2].
    assert batch_out[2] < ungated[2]
    # Row 4 (after Logoff at row 3) must be cleanly reset -> equals raw ungated[4].
    assert batch_out[4] == pytest.approx(ungated[4], abs=1e-12)

    # Causality: changing row 5 cannot affect rows 0..4.
    ungated_mut = ungated.copy()
    ungated_mut[5] = 0.0
    assert np.allclose(batch_out[:5], acc.apply_frame(df, ungated_mut, gated)[:5], atol=1e-12)

    # Exact online equivalence + learn=False zero mutation.
    state: dict = {}
    for i, row in df.iterrows():
        probe = acc.step_scalar(state, row["subject_id"], row["host_id"], timestamp_to_seconds(row["timestamp"]),
                                row["action_canonical"], float(ungated[i]), bool(gated[i]), learn=False)
        live = acc.step_scalar(state, row["subject_id"], row["host_id"], timestamp_to_seconds(row["timestamp"]),
                               row["action_canonical"], float(ungated[i]), bool(gated[i]), learn=True)
        assert probe == pytest.approx(live, abs=1e-12)
        assert live == pytest.approx(batch_out[i], abs=1e-12)


def test_pre_exfil_lead_time_metric_is_exact() -> None:
    from zt_engine.eval.metrics import compute_pre_exfil_lead_time

    df = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2011-02-01 00:00:00"),
                pd.Timestamp("2011-02-01 00:30:00"),
                pd.Timestamp("2011-02-01 02:00:00"),
            ],
            "subject_id": ["U1", "U1", "U1"],
            "action_canonical": ["Device_Event", "File_Write", "File_Write"],
            "exfil_channel_flag": [False, True, True],
            "eval_is_malicious_event": [True, True, True],
            "eval_is_insider_window": [True, True, True],
            "eval_scenario_id": [1, 1, 1],
        }
    )
    # Blocked right at t=00:00 (30 min before first File_Write exfil, 2h before campaign end).
    out = compute_pre_exfil_lead_time(df, np.array([True, False, False]))
    assert out["overall"]["insiders_detected"] == 1
    assert out["overall"]["pre_exfil_rate"] == pytest.approx(1.0)
    assert out["overall"]["median_lead_time_before_end_hours"] == pytest.approx(2.0)
    assert out["overall"]["median_mttd_minutes"] == pytest.approx(0.0)


def test_gate_rank_tier_separates_structural_and_statistical_gates() -> None:
    """Two-tier gate ranking puts strict structural gates above statistical surge gates using benign val rates only."""
    from zt_engine.engine.gates import (
        GATE_ADMIN_SUP_HOST,
        GATE_EXTREME_USB_SURGE,
        GATE_FOREIGN_HOST,
        NO_GATE,
        gate_rank_tier,
    )

    reasons = np.array([NO_GATE, GATE_EXTREME_USB_SURGE, GATE_FOREIGN_HOST, GATE_ADMIN_SUP_HOST], dtype=object)
    val_rates = {
        GATE_FOREIGN_HOST: 0.0,
        GATE_ADMIN_SUP_HOST: 5.74e-6,
        GATE_EXTREME_USB_SURGE: 3.16e-4,
    }
    tiers = gate_rank_tier(reasons, val_rates)
    assert tiers.tolist() == [0.0, 1.0, 2.0, 2.0]
    # Fallback without val_rates agrees.
    assert gate_rank_tier(reasons, None).tolist() == [0.0, 1.0, 2.0, 2.0]


def test_baselines_run_causally_with_finite_scores() -> None:
    """All 5 same-protocol baselines run cleanly end-to-end on synthetic data including unseen cold-start users."""
    from zt_engine.eval.baselines import (
        CausalTabularEncoder,
        evaluate_baseline_risk,
        render_baseline_comparison_md,
        run_deeplog,
        run_gids_lite,
        run_isfl_ae,
        run_isolation_forest,
        run_lan_unsup,
    )
    from zt_engine.pipeline import prepare_cert

    rng = np.random.RandomState(7)
    rows = []
    users = [f"U{i:02d}" for i in range(10)]
    for u_idx, uid in enumerate(users):
        role = "ITAdmin" if u_idx == 0 else "Engineer"
        for day in range(45):
            ts = pd.Timestamp("2010-08-01 09:00:00") + pd.Timedelta(days=day * 5, minutes=int(rng.randint(0, 60)))
            is_test = ts >= pd.Timestamp("2011-01-01")
            mal = bool(is_test and u_idx in (1, 9) and day % 3 == 0)
            rows.append(
                {
                    "timestamp": ts,
                    "subject_id": uid,
                    "subject_role_tier": role,
                    "subject_domain": "R&D",
                    "subject_supervisor_id": "U00",
                    "subject_ldap_active": True,
                    "host_id": f"PC-{u_idx:02d}" if not mal else "PC-03",
                    "action_canonical": "Device_Event" if mal else "File_Read",
                    "asset_id": "removable|doc" if mal else "local|doc",
                    "asset_sensitivity": 1 if mal else 3,
                    "exfil_channel_flag": mal,
                    "cross_domain_flag": mal,
                    "device_alert_level": 0.0,
                    "usb_mounted": mal,
                    "removable_exe_write": False,
                    "event_seq": day,
                    "eval_is_malicious_event": mal,
                    "eval_is_insider_window": mal,
                    "eval_scenario_id": 2 if mal else 0,
                    "eval_is_decoy_hit": False,
                }
            )
    df = pd.DataFrame(rows)
    cfg = {
        "project": {"seed": 42},
        "split": {
            "train": ["2010-01-01", "2010-10-31"],
            "val": ["2010-11-01", "2010-12-31"],
            "test": ["2011-01-01", "2011-05-31"],
            "unseen_user_ratio": 0.2,
        },
        "models": {"dedicated_owner_threshold": 0.6},
        "training": {"purge_train_malicious": False},
    }
    prepared = prepare_cert(df, cfg)
    enc = CausalTabularEncoder().fit(prepared.splits.train)
    x_all = enc.transform(prepared.ctx)
    assert np.isfinite(x_all).all()

    results = {}
    for name, fn in (
        ("isolation_forest", lambda: run_isolation_forest(prepared, x_all, seed=42, max_fit_rows=500)),
        ("gids_lite", lambda: run_gids_lite(prepared, seed=42)),
        ("isfl_ae", lambda: run_isfl_ae(prepared, x_all, device_name="cpu", seed=42, stage1_epochs=2, stage2_epochs=2, batch_size=64)),
        ("deeplog", lambda: run_deeplog(prepared, device_name="cpu", seed=42, epochs=2, samples_per_epoch=128)),
        ("lan_unsup", lambda: run_lan_unsup(prepared, device_name="cpu", seed=42, epochs=2, samples_per_epoch=128)),
    ):
        risk, fit_s, score_s = fn()
        assert len(risk) == len(prepared.ctx) and np.isfinite(risk).all()
        results[name] = evaluate_baseline_risk(name, risk, prepared, fit_seconds=fit_s, score_seconds=score_s)
        assert 0.0 <= results[name]["test"]["roc_auc"] <= 1.0
        # Verify per-scenario enum blocking computes non-zero recall when malicious rows are flagged.
        if results[name]["test"]["blocked_at_operating_point"]["recall"] > 0.0:
            assert results[name]["per_scenario"]["scenario_2"]["event_recall"] > 0.0

    md = render_baseline_comparison_md(results, meta={"total_events": len(df), "test_events": len(prepared.splits.test), "test_positives": int(prepared.splits.test["eval_is_malicious_event"].sum()), "unseen_users": len(prepared.splits.unseen_users), "device": "cpu"})
    assert "ISFL-AE (IEEE TIFS'26)" in md and "LAN-Unsup (IEEE TIFS'24)" in md and "GIDS-Lite (ACM CCS'26)" in md
