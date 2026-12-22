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

    for name in (
        "mvp_local_cpu.yaml", "mvp_local_r62_cpu.yaml",
        "colab_t4_full.yaml", "colab_t4_full_r62.yaml", "colab_t4_full_r62_calendar.yaml",
    ):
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
        # V2.0 switches: every key the pipeline reads for the shrinkage, the deeper context forest,
        # the joint channel, the logoff residual and the SA-ZT exemption.
        assert {"enabled", "kappa", "alpha_dev", "alpha_nll", "trim_q", "dev_std_floor", "nll_std_floor", "min_user_events"} <= set(config["models"]["m3_behavior"]["bayesian_shrinkage"])
        assert {"max_samples", "user_shift_prior", "tail_start", "tail_slope"} <= set(config["models"]["m5_context"])
        assert {"enabled", "use_random_proj", "n_raw_trees", "n_proj_groups", "trees_per_proj", "max_samples", "weight", "corroboration_p"} <= set(config["models"]["m6_joint"])
        assert "logoff_residual_carry" in config["session_risk"] and "inactive_offhours_usb_no_step_up" in config["policy"]
    colab = load_config(ROOT / "configs" / "colab_t4_full.yaml")
    assert colab["project"]["device"] == "auto" and colab["processed_data"]["cert_full_parquet"]
    assert str(resolve_device("auto")) in ("cpu", "cuda")


def test_local_and_colab_configs_share_every_algorithm_parameter() -> None:
    """The sealed V2.0 configuration: both configs carry the same law and the same switches, and differ
    only in scale (M3 training schedule, users, paths, device, outputs)."""
    from zt_engine.engine.fusion import DEFAULT_WEIGHTS
    from zt_engine.pipeline import load_config

    local = load_config(ROOT / "configs" / "mvp_local_cpu.yaml")
    colab = load_config(ROOT / "configs" / "colab_t4_full.yaml")
    assert local["split"] == colab["split"]
    schedule = {"epochs", "batch_size", "steps_per_epoch", "samples_per_epoch"}
    for name in local["models"]:
        if name == "m3_behavior":
            assert {k: v for k, v in local["models"][name].items() if k not in schedule} == {k: v for k, v in colab["models"][name].items() if k not in schedule}
        else:
            assert local["models"][name] == colab["models"][name], name
    for section in ("fusion", "session_risk", "training", "policy", "hard_gates", "calibration", "zero_shot", "context", "evaluation"):
        assert local.get(section) == colab.get(section), section
    # The sealed law and switches, spelled out so a later edit cannot drift them silently.
    assert local["fusion"]["mode"] == "noisy_or" and local["training"]["purge_train_malicious"] is False
    m5, m6 = local["models"]["m5_context"], local["models"]["m6_joint"]
    assert (m5["max_samples"], m5["tail_start"], m5["tail_slope"]) == (16384, 2.0, 0.40)
    assert m6["enabled"] is True and m6["use_random_proj"] is False and m6["n_raw_trees"] + m6["n_proj_groups"] * m6["trees_per_proj"] == 128
    assert m6["weight"] == DEFAULT_WEIGHTS["m6_joint"] == 0.55
    assert local["session_risk"]["logoff_residual_carry"] is True and local["policy"]["inactive_offhours_usb_no_step_up"] is True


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


# --------------------------------------------------------------------------- V2.0: shrinkage, joint channel, guards
def _six_channel_frame(n_users: int = 30, n_events: int = 70, seed: int = 5) -> pd.DataFrame:
    """Synthetic CERT-like stream carrying every context column the six channels read."""
    rng = np.random.RandomState(seed)
    roles = ["ITAdmin", "Sup", "Engineer", "LineWorker", "FieldOps", "Other"]
    actions = ["Logon", "Logoff", "File_Read", "File_Write", "Device_Event"]
    rows = []
    for user in range(n_users):
        role = roles[user % len(roles)]
        for i in range(n_events):
            action = str(rng.choice(actions, p=[0.25, 0.2, 0.3, 0.1, 0.15]))
            rows.append(
                {
                    "timestamp": pd.Timestamp("2010-01-04 08:00") + pd.Timedelta(hours=137 * i + 5 * user, minutes=int(rng.randint(0, 300))),
                    "subject_id": f"U{user:03d}", "subject_role_tier": role, "subject_domain": ["R&D", "MFG", "ADMIN"][user % 3],
                    "host_id": "PC-9999" if rng.rand() < 0.08 else f"PC-{user:04d}",
                    "asset_id": "host_access" if action in ("Logon", "Logoff", "Device_Event") else f"local|{rng.choice(['doc', 'pdf'])}|doc",
                    "asset_sensitivity": int(rng.choice([1, 2, 3], p=[0.1, 0.2, 0.7])), "action_canonical": action,
                    "exfil_channel_flag": action == "File_Write" and rng.rand() < 0.3, "device_alert_level": 0.0,
                    "cross_domain_flag": bool(rng.rand() < 0.1), "usb_mounted": action == "Device_Event" and rng.rand() < 0.8,
                    "removable_exe_write": False, "subject_supervisor_id": f"U{user - 1:03d}" if user % 7 == 3 else "",
                    "subject_ldap_active": bool(rng.rand() > 0.03), "event_seq": len(rows),
                    "eval_is_malicious_event": False, "eval_is_insider_window": False, "eval_is_decoy_hit": False,
                    "eval_is_itadmin": role == "ITAdmin", "eval_scenario_id": 0, "eval_is_sup_pc": False,
                }
            )
    return pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)


def test_m3_bayesian_shrinkage_cold_start_and_causality() -> None:
    """Unseen users (`n_u = 0`) keep the role reference bit for bit; profiled users shrink inside
    floored scales fitted on train only; the shrunk score is strictly causal."""
    import torch

    from zt_engine.models.m3_behavior import DEFAULT_SHRINKAGE, M3TrainData, BehaviorTrustModel

    cfg = dict(DEFAULT_SHRINKAGE)
    torch.manual_seed(0)
    frame = _synthetic_context_frame(n_users=6, n_events=80, seed=11)
    loss = np.ones(len(frame), dtype=bool)
    common = dict(window_size=20, hidden_dim=16, device="cpu")
    shrink = BehaviorTrustModel(bayesian_shrinkage=cfg, **common).fit(M3TrainData(df=frame, loss_mask=loss), epochs=1, batch_size=16, seed=0)
    plain = BehaviorTrustModel(bayesian_shrinkage={"enabled": False}, **common).fit(M3TrainData(df=frame, loss_mask=loss), epochs=1, batch_size=16, seed=0)

    # (a) cold start: a user without train history is never charged for the missing baseline.
    ghost = frame[frame["subject_id"] == "U001"].copy()
    ghost["subject_id"] = "UNSEEN"
    probe = pd.concat([frame, ghost], ignore_index=True)
    unseen = (probe["subject_id"] == "UNSEEN").to_numpy()
    on, off = shrink.score_frame(probe), plain.score_frame(probe)
    assert "UNSEEN" not in shrink.user_count
    for left, right in (
        (on.trust, off.trust),
        (on.extras["nll_ratio"], off.extras["nll_ratio"]),
        (on.extras["deviation_ratio"], off.extras["deviation_ratio"]),
    ):
        assert np.array_equal(left[unseen], right[unseen])
    assert np.abs(on.trust[~unseen] - off.trust[~unseen]).max() > 1e-4  # ... while profiled users do shrink

    # (b) profiled users: 5%-trimmed own prototype, scales floored at a share of the role's scale.
    stats, table = shrink._user_stats, shrink.shrink
    assert len(shrink.user_count) == 6 and set(shrink.user_count.values()) == {79}  # every event but the first has depth >= 1
    for user, index in shrink._user_index.items():
        role = frame.loc[frame["subject_id"] == user, "subject_role_tier"].iloc[0]
        n_u, _, s_dev, _, s_nll = stats[index]
        assert 0.0 < n_u / (n_u + cfg["kappa"]) < 1.0
        assert s_dev >= cfg["dev_std_floor"] * table["dev_scale"][role] - 1e-12
        assert s_nll >= cfg["nll_std_floor"] * table["nll_scale"][role] - 1e-12
    rows = np.flatnonzero((frame["subject_id"] == "U000").to_numpy() & (shrink._fitted_cache["depth"] >= 1))
    keep = int(np.ceil(cfg["trim_q"] * len(rows)))
    trimmed = rows[np.argsort(shrink._fitted_cache["dev"][rows], kind="stable")[:keep]]
    hidden = shrink._fitted_cache["states"][trimmed].astype(np.float64)
    proto = hidden.mean(axis=0)
    d_user = 1.0 - (hidden * proto / np.linalg.norm(proto)).sum(axis=1)
    median = float(np.median(d_user))
    mad = 1.4826 * float(np.median(np.abs(d_user - median)))
    first = shrink._user_index["U000"]
    assert stats[first, 1] == pytest.approx(median, abs=1e-12)
    assert stats[first, 2] == pytest.approx(max(mad, cfg["dev_std_floor"] * table["dev_scale"]["ITAdmin"]), rel=1e-9)

    # (c) strictly causal: perturbing steps >= t + 1 leaves every quantity up to t untouched.
    base = _synthetic_context_frame(n_users=1, n_events=24, seed=3)
    rng = np.random.RandomState(0)
    t = int(rng.randint(4, 20))
    before, after = shrink.score_frame(base), shrink.score_frame(_perturb_later_steps(base, t, rng))
    for name in ("trust", "confidence"):
        assert np.max(np.abs(getattr(before, name)[: t + 1] - getattr(after, name)[: t + 1])) < 1e-6
    for name in ("nll_ratio", "deviation_ratio", "state_vec"):
        assert np.max(np.abs(before.extras[name][: t + 1] - after.extras[name][: t + 1])) < 1e-6
    assert before.extras["state_vec"].shape == (24, 16) and before.extras["state_vec"].dtype == np.float32
    assert np.allclose(np.linalg.norm(before.extras["state_vec"], axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("use_random_proj", [True, False])
def test_m6_joint_anti_leakage_role_buckets_and_online_parity(use_random_proj: bool) -> None:
    """The joint channel refuses leaking columns, isolates ITAdmin separately, and its batch and
    single-request paths agree with and without the random projections."""
    import zt_engine.pipeline as pipeline_module
    from zt_engine.models.m6_joint import (
        ITADMIN_BUCKET,
        ITADMIN_MIN_ROWS,
        NONADMIN_BUCKET,
        NON_ADMIN_ROLES,
        TAIL_DEPTH,
        TAIL_SLOPE,
        TAIL_START,
        M6_RAW_INPUT_COLUMNS,
        JointIsolationModel,
    )

    # (a) the raw input list is clean, and the leaking columns are exactly the ones it must refuse.
    assert len(M6_RAW_INPUT_COLUMNS) == 18 and find_leaking_columns(M6_RAW_INPUT_COLUMNS) == []
    assert find_leaking_columns([*M6_RAW_INPUT_COLUMNS, "device_alert_level", "eval_is_malicious_event"]) == ["device_alert_level", "eval_is_malicious_event"]
    assert not {"device_alert_level", "m3_nll_ratio", "m3_dev_ratio"} & set(M6_RAW_INPUT_COLUMNS)

    prepared = pipeline_module.prepare_cert(_six_channel_frame(), _small_config())
    train = prepared.splits.train.reset_index(drop=True)
    rng = np.random.RandomState(0)
    states = rng.normal(size=(len(train), 16)).astype(np.float32)
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    model = JointIsolationModel(seed=42, use_random_proj=use_random_proj).fit(train, state_vec=states)
    roles = train["subject_role_tier"].astype(str).to_numpy()
    admin = roles == "ITAdmin"
    assert int(admin.sum()) >= ITADMIN_MIN_ROWS

    # (b) role buckets: ITAdmin is isolated on its own; everybody else shares one forest.
    assert model.shared_bucket is False and set(model.buckets) == {ITADMIN_BUCKET, NONADMIN_BUCKET}
    assert model.buckets[ITADMIN_BUCKET].with_role is False and model.buckets[NONADMIN_BUCKET].with_role is True
    assert len(NON_ADMIN_ROLES) == 5 and "ITAdmin" not in NON_ADMIN_ROLES
    own, shared = model.buckets[ITADMIN_BUCKET].forest, model.buckets[NONADMIN_BUCKET].forest
    assert len(own.roots) == len(shared.roots) == 128 and not np.array_equal(own.threshold, shared.threshold)
    assert model.fit_log[ITADMIN_BUCKET]["raw_trees"] == (96 if use_random_proj else 128)
    assert model.fit_log[ITADMIN_BUCKET]["oblique_trees"] == (32 if use_random_proj else 0)
    assert model.fit_log[NONADMIN_BUCKET]["oblique_trees"] == (32 if use_random_proj else 0)
    routing = dict((bucket.name, len(rows)) for bucket, rows in model._assignments(roles))
    assert routing == {NONADMIN_BUCKET: int((~admin).sum()), ITADMIN_BUCKET: int(admin.sum())}
    assert model.buckets[ITADMIN_BUCKET].tail == {}  # ITAdmin is calibrated on its own bucket only
    assert set(model.buckets[NONADMIN_BUCKET].tail) <= set(NON_ADMIN_ROLES)

    # (c) batch == single request, on the same causal state vectors.
    probe = prepared.ctx.reset_index(drop=True).iloc[:600]
    states_probe = rng.normal(size=(len(probe), 16)).astype(np.float32)
    states_probe /= np.linalg.norm(states_probe, axis=1, keepdims=True)
    batch = model.score_columns(model.columns_of(probe), state_vec=states_probe)
    single = [model.score_row(row, m3_state=states_probe[i]) for i, row in probe.iterrows()]
    assert max(abs(float(s.trust[0]) - batch.trust[i]) for i, s in enumerate(single)) < 1e-5
    assert max(abs(float(s.confidence[0]) - batch.confidence[i]) for i, s in enumerate(single)) == 0.0
    assert max(abs(float(s.extras["isolation_score"][0]) - batch.extras["isolation_score"][i]) for i, s in enumerate(single)) == 0.0
    assert np.array_equal(batch.trust, np.exp(-TAIL_SLOPE * np.clip(-np.log10(batch.extras["tail_quantile"]) - TAIL_START, 0.0, TAIL_DEPTH)))
    assert (batch.confidence == 0.80).all() and np.isfinite(batch.trust).all() and batch.trust.min() < 0.9
    unseen_action = model.score_row(dict(probe.iloc[0].to_dict(), action_canonical="Cmd_Exec"), m3_state=states_probe[0])
    assert unseen_action.confidence[0] == 0.25 and "m6_joint_unseen_action_class" in unseen_action.reasons[0]

    # (d) the leaking columns change nothing even when present, and a missing state is tolerated.
    hostile = probe.copy()
    hostile["device_alert_level"], hostile["eval_is_malicious_event"] = 1.0, True
    hostile["m3_nll_ratio"], hostile["m3_dev_ratio"] = 99.0, 99.0
    dirty = model.score_columns(model.columns_of(hostile), state_vec=states_probe)
    assert np.array_equal(dirty.trust, batch.trust) and np.array_equal(dirty.confidence, batch.confidence)
    without_state = model.score_columns(model.columns_of(probe))
    assert np.isfinite(without_state.trust).all() and without_state.trust.shape == batch.trust.shape

    # (e) too few ITAdmin train rows: one shared bucket instead of a forest of its own.
    few = pd.concat([train[~admin].iloc[:500], train[admin].iloc[: ITADMIN_MIN_ROWS - 1]])
    small = JointIsolationModel(seed=42, use_random_proj=use_random_proj).fit(few, state_vec=rng.normal(size=(len(few), 16)).astype(np.float32))
    assert small.shared_bucket is True and len(small.buckets) == 1
    routed = [(bucket.name, len(rows)) for bucket, rows in small._assignments(np.array(["ITAdmin", "Engineer", "Sup"], dtype=object))]
    assert routed == [(NONADMIN_BUCKET, 3)]  # everybody, ITAdmin included, through the one shared forest


def test_m2_unseen_user_daytime_usb_neutral_and_offhours_penalized() -> None:
    """An unseen user's daytime mount on the own terminal is a neutral low-confidence prior; the
    high-risk evidence keeps the full penalty, and seen users keep their own baseline."""
    from zt_engine.models.m2_device import (
        ROUTINE_USB_CONFIDENCE,
        TRUST_EXE_WRITE,
        TRUST_FOREIGN_HOST,
        TRUST_OFF_HOURS,
        TRUST_ROUTINE,
        TRUST_UNUSUAL_USER,
        TRUST_UNKNOWN_USER_USB,
        UNKNOWN_USB_ROUTINE_CONF,
        UNKNOWN_USER_CONFIDENCE,
        UNKNOWN_USER_USB_HABIT_7D,
        DeviceTrustModel,
    )

    train = pd.DataFrame(
        {
            "subject_id": ["U1"] * 30 + ["U2"] * 30, "subject_role_tier": ["Engineer"] * 60,
            "action_canonical": ["Device_Event"] * 30 + ["Logon"] * 30, "usb_mounted": [True] * 30 + [False] * 30,
            "device_alert_level": [0.0] * 60, "host_class": [1] * 60, "is_off_hours": [False] * 60,
            "removable_exe_write": [False] * 60,
        }
    )
    m2 = DeviceTrustModel().fit(train)
    probe = pd.DataFrame(
        {
            #          day/own  night/own  habit 7d  day/foreign  exe write  day/own   seen, never used USB
            "subject_id": ["NEW"] * 6 + ["U2"], "subject_role_tier": ["Engineer"] * 7,
            "action_canonical": ["Device_Event"] * 7, "usb_mounted": [True] * 7, "device_alert_level": [0.0] * 7,
            "host_class": [1, 1, 1, 3, 1, 1, 1], "is_off_hours": [False, True, False, False, False, False, False],
            "removable_exe_write": [False, False, False, False, True, False, False],
            "recent_usb_count_24h": [1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 0.0],
            "recent_usb_count_7d": [1.0, 1.0, float(UNKNOWN_USER_USB_HABIT_7D), 1.0, 1.0, 1.0, 0.0],
        }
    )
    s = m2.score_frame(probe)
    assert TRUST_UNKNOWN_USER_USB == 0.78 and UNKNOWN_USB_ROUTINE_CONF == 0.25 and UNKNOWN_USER_USB_HABIT_7D == 5
    # daytime mount on the own terminal by an unseen user: neutral prior, low confidence, no penalty reason
    assert s.trust[0] == pytest.approx(TRUST_UNKNOWN_USER_USB) and s.confidence[0] == UNKNOWN_USB_ROUTINE_CONF
    assert "m2_unusual_usb_user" not in s.reasons[0]
    # an established trailing-7d habit is routine even without train history
    assert s.trust[2] == pytest.approx(TRUST_ROUTINE) and s.confidence[2] == ROUTINE_USB_CONFIDENCE == 0.45
    # off-hours / foreign terminal / executable write: the full penalty at the raised confidence
    assert s.trust[1] == pytest.approx(TRUST_OFF_HOURS) == 0.35 and s.confidence[1] == UNKNOWN_USER_CONFIDENCE == 0.60
    assert s.trust[3] == pytest.approx(TRUST_FOREIGN_HOST) == 0.30 and s.confidence[3] == UNKNOWN_USER_CONFIDENCE
    assert s.trust[4] == pytest.approx(TRUST_EXE_WRITE) == 0.15 and s.confidence[4] == UNKNOWN_USER_CONFIDENCE
    assert "m2_usb_off_hours" in s.reasons[1] and "m2_usb_on_foreign_host" in s.reasons[3]
    assert "m2_exe_written_to_removable_media" in s.reasons[4]
    # a seen user who never used removable media in training keeps the old strong penalty
    assert s.trust[6] == pytest.approx(TRUST_UNUSUAL_USER) and s.confidence[6] >= 0.85
    assert "m2_unusual_usb_user" in s.reasons[6]


def test_m4_non_asset_idle_confidence_and_sazt_inactive_offhours_usb() -> None:
    """Logon / Logoff / device telemetry on a public asset is idle for M4, and SA-ZT no longer
    exempts the own-terminal read of a roster-less account off hours with removable media attached."""
    from zt_engine.engine.fusion import FusedTrustResult
    from zt_engine.engine.mock_pep import DecisionAction
    from zt_engine.engine.policy_sazt import SAZTPolicyEngine
    from zt_engine.models.m4_permission import NON_ASSET_ACTIONS, NON_ASSET_IDLE_CONFIDENCE, PermissionMatchModel

    train = pd.DataFrame(
        {
            # U1 logs on a lot but never logs off, mounts media or reads files on the record.
            "subject_id": ["U1"] * 8000 + ["U2"] * 150 + ["U3"] * 100 + ["U4"] * 400,
            "subject_role_tier": ["Engineer"] * 8650,
            "action_canonical": ["Logon"] * 8000 + ["Logoff"] * 150 + ["Device_Event"] * 100 + ["File_Read"] * 400,
            "asset_sensitivity": [3] * 8650, "exfil_channel_flag": [False] * 8650, "cross_domain_flag": [False] * 8650,
        }
    )
    m4 = PermissionMatchModel().fit(train)
    probe = pd.DataFrame(
        {
            "subject_id": ["U1"] * 5 + ["U4"], "subject_role_tier": ["Engineer"] * 6,
            #     routine Logon | Logoff U1 never does | Device_Event idem | c1 asset | export channel | routine File_Read
            "action_canonical": ["Logon", "Logoff", "Device_Event", "Logon", "Logon", "File_Read"],
            "asset_sensitivity": [3, 3, 3, 1, 3, 3], "exfil_channel_flag": [False, False, False, False, True, False],
            "cross_domain_flag": [False] * 6,
        }
    )
    s = m4.score_frame(probe)
    assert NON_ASSET_ACTIONS == frozenset({"Logon", "Logoff", "Device_Event"}) and NON_ASSET_IDLE_CONFIDENCE == 0.25
    assert s.trust[0] > 0.95 and s.confidence[0] == NON_ASSET_IDLE_CONFIDENCE  # a trusted non-asset event is idle
    assert (s.trust[1:3] < 0.95).all() and (s.confidence[1:3] == 0.9).all()  # an untrusted one still carries evidence
    assert s.confidence[3] == 0.9 and s.confidence[4] == 0.9  # a classified (c1) asset / an export channel is evidence
    assert s.trust[5] > 0.95 and s.confidence[5] == 0.9  # ... and a trusted data action is never idle

    policy = SAZTPolicyEngine()
    risky = FusedTrustResult(0.10, 0.0, False)
    read = {"asset_sensitivity": 1, "action_canonical": "File_Read", "host_class": 1, "exfil_channel_flag": False, "subject_role_tier": "Engineer"}
    assert policy.evaluate(risky, read) is DecisionAction.STEP_UP_AUTH  # a roster account keeps the guard
    dormant = dict(read, subject_ldap_active=False, is_off_hours=True, usb_mounted=True)
    assert policy.evaluate(risky, dormant) is DecisionAction.BLOCK  # ... withdrawn only for the full combination
    assert policy.evaluate(risky, dict(dormant, usb_mounted=False)) is DecisionAction.STEP_UP_AUTH
    assert policy.evaluate(risky, dict(dormant, is_off_hours=False)) is DecisionAction.STEP_UP_AUTH
    assert policy.evaluate(risky, dict(dormant, subject_ldap_active=True)) is DecisionAction.STEP_UP_AUTH
    assert policy.evaluate(FusedTrustResult(0.0, 0.0, True, "GATE_X"), read) is DecisionAction.BLOCK  # never softens a gate
    assert SAZTPolicyEngine(inactive_offhours_usb_no_step_up=False).evaluate(risky, dormant) is DecisionAction.STEP_UP_AUTH
    frame = pd.DataFrame(
        [
            dict(read, subject_ldap_active=False, is_off_hours=True, usb_mounted=True),
            dict(read, subject_ldap_active=False, is_off_hours=True, usb_mounted=False),
            dict(read, subject_ldap_active=True, is_off_hours=True, usb_mounted=True),
            dict(read, subject_ldap_active=False, is_off_hours=False, usb_mounted=True),
        ]
    )
    expected = ["BLOCK", "STEP_UP_AUTH", "STEP_UP_AUTH", "STEP_UP_AUTH"]
    assert [a.value for a in policy.evaluate_frame(frame, np.full(4, 0.10), np.zeros(4, dtype=bool))] == expected
    assert [policy.evaluate(risky, row).value for row in frame.to_dict("records")] == expected
    # Rule switched off (the V1.5.1 ablation setting): the frame path keeps the exemption everywhere.
    legacy = SAZTPolicyEngine(inactive_offhours_usb_no_step_up=False)
    assert [a.value for a in legacy.evaluate_frame(frame, np.full(4, 0.10), np.zeros(4, dtype=bool))] == ["STEP_UP_AUTH"] * 4
    assert [legacy.evaluate(risky, row).value for row in frame.to_dict("records")] == ["STEP_UP_AUTH"] * 4
    # Missing context columns are the safe default: on the roster / working hours / no media.
    bare = frame.drop(columns=["subject_ldap_active", "is_off_hours", "usb_mounted"])
    assert [a.value for a in policy.evaluate_frame(bare, np.full(4, 0.10), np.zeros(4, dtype=bool))] == ["STEP_UP_AUTH"] * 4
    assert policy.evaluate(risky, read) is DecisionAction.STEP_UP_AUTH


@pytest.mark.parametrize("use_random_proj", [True, False])
def test_full_6channel_online_matches_batch_zero_mismatch(use_random_proj: bool) -> None:
    """End-to-end six-channel pipeline: every channel and the fused trust agree online / batch,
    zero decision mismatches, and `learn=False` scores without any side effect."""
    import zt_engine.pipeline as pipeline_module
    from zt_engine.engine.fusion import EXTENDED_MODEL_ORDER
    from zt_engine.online import OnlineScorer

    config = _small_config()
    config["models"]["m6_joint"]["use_random_proj"] = use_random_proj
    prepared = pipeline_module.prepare_cert(_six_channel_frame(), config)
    pipe = pipeline_module.TrustPipeline(config).fit(prepared)
    assert pipe.active_models == EXTENDED_MODEL_ORDER and pipe.models["m6_joint"].shared_bucket is False
    assert pipe.fusion.names == EXTENDED_MODEL_ORDER and pipe.fusion.corroborated_channels == ("m6_joint",)
    scored = pipe.score(prepared.ctx.reset_index(drop=True), reuse_ctx=True)  # batch, row labels 0..n-1
    ctx = prepared.ctx.reset_index(drop=True).sort_values("timestamp", kind="stable")  # chronological, labels kept
    scorer = OnlineScorer(pipe)
    online = {label: scorer.submit(row) for label, row in ctx.iterrows()}
    report = pipeline_module.online_consistency(online, scored)
    for name in (*EXTENDED_MODEL_ORDER, "fused"):
        assert report[f"max_abs_diff_{name}"] < 1e-5, report
    assert report["decision_mismatches"] == 0 and report["rows"] == len(ctx)
    assert scored["trust_m6"].min() < 0.9 and (scored["conf_m6"] == 0.80).all()  # the joint channel is alive
    assert {"m6_joint", "Full_System"} <= set(pipeline_module.module_ablation(scored))

    # `learn=False` scores identically and leaves every per-subject state untouched.
    for label in ctx.index.to_numpy()[::97]:
        row = ctx.loc[label]
        depths = {subject: state.depth for subject, state in scorer.states.items()}
        sessions = {key: (slot.accum, slot.last_ts) for key, slot in scorer._session_state.items()}
        probe = scorer.submit(row, learn=False)
        assert {subject: state.depth for subject, state in scorer.states.items()} == depths
        assert {key: (slot.accum, slot.last_ts) for key, slot in scorer._session_state.items()} == sessions
        live = scorer.submit(row, learn=True)
        assert abs(probe["fused"].trust_score - live["fused"].trust_score) < 1e-12
        assert probe["action"] is live["action"]



@pytest.mark.parametrize(
    "joint, shrinkage, v2_rules",
    [(None, False, False), (False, True, False), (True, True, False), (False, True, True)],
    ids=["step1-2_five_channel", "step3_raw_joint", "step4_hybrid_joint", "step5a_raw_joint_rules_on"],
)
def test_v2_step_ablation_switch_combinations_run_end_to_end(tmp_path, request, joint, shrinkage, v2_rules) -> None:
    """Every setting of the V2.0 switches completes the whole `run_mvp` flow: the frame-based SA-ZT
    path with the new rule off (it crashed on real data while every unit test ran with it on), a
    five-channel fusion, and the joint channel in both forest modes."""
    import yaml

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.test_pipeline_smoke import build_corpus

    from zt_engine.engine.fusion import EXTENDED_MODEL_ORDER, MODEL_ORDER
    from zt_engine.pipeline import run_mvp

    corpus = build_corpus(tmp_path)
    config = yaml.safe_load((corpus / "config.yaml").read_text(encoding="utf-8"))
    models = config["models"]
    models["m3_behavior"]["bayesian_shrinkage"]["enabled"] = shrinkage
    models["m6_joint"]["enabled"] = joint is not None
    if joint is not None:
        models["m6_joint"]["use_random_proj"] = joint
    config["session_risk"]["logoff_residual_carry"] = v2_rules
    config["policy"]["inactive_offhours_usb_no_step_up"] = v2_rules
    tag = request.node.callspec.id
    config["outputs"] = {"dir": f"outputs/{tag}", "checkpoints_dir": f"checkpoints/{tag}"}
    config_path = corpus / f"config_{tag}.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    results = run_mvp(config_path, base_dir=corpus, skip_ablation_b=True)

    six = joint is not None
    assert tuple(results["active_models"]) == (EXTENDED_MODEL_ORDER if six else MODEL_ORDER)
    systems = set(results["ablation_a_cert_test_modules"])
    assert {*MODELS, "Fusion_noGate", "HardGates_only", "Full_System"} <= systems
    assert ("m6_joint" in systems) is six
    consistency = results["latency"]["consistency_online_vs_batch"]
    assert consistency["decision_mismatches"] == 0
    assert all(value < 1e-5 for key, value in consistency.items() if key.startswith("max_abs_diff")), consistency
    assert ("max_abs_diff_m6_joint" in consistency) is six
    decisions = results["test_decisions"]
    assert decisions and set(decisions) <= {"ALLOW", "STEP_UP_AUTH", "MASK", "BLOCK"}
    assert {"strict_zero_shot", "unsupervised_target_adapted", "few_shot_0.01", "few_shot_0.05"} <= set(
        results["zero_shot_cert_to_spedia"]["transfer_settings"]
    )



def test_fusion_tail_rank_keeps_every_sealed_knot_and_ramps_only_below_a_knot() -> None:
    """The survival function is the sealed V1.5.1 rank at every duplicated validation value (no mass
    bleeds into the empty interval below a value, and the smoothing shifts no cluster), continuous
    under float noise, and never more than one rank from the sealed law in between."""
    from zt_engine.engine.fusion import MODEL_ORDER, RANK_SMOOTHING, TailRiskFusion

    def fitted(risks: np.ndarray) -> TailRiskFusion:
        risks = np.asarray(risks, dtype=np.float64)
        return TailRiskFusion(names=MODEL_ORDER[:1]).fit(
            1.0 - risks[:, None], np.ones((len(risks), 1)), np.ones(len(risks), dtype=bool), np.zeros(len(risks), dtype=bool)
        )

    def p(fusion: TailRiskFusion, x: float) -> float:
        return float(fusion.tail_probability(1.0 - np.array([[x]]))[0, 0])

    def sealed(risks: np.ndarray, x: np.ndarray) -> np.ndarray:  # the V1.5.1 law itself: `np.interp` over the sorted risks
        return 1.0 - np.interp(x, np.sort(risks), np.arange(len(risks), dtype=np.float64)) / len(risks)

    # (a) two clusters: both knots keep the sealed value exactly and so does everything beyond the
    #     top; the open interval is the step (0.50, not the ~0.25 a line between the knots gives at 0.30).
    risks = np.array([0.0] * 400 + [0.6] * 400)
    fusion = fitted(risks)
    window = RANK_SMOOTHING * 0.6 / 800
    assert fusion._cdf[0]["window"] == window and 0.0 < window < 0.6
    low, high = 1.0 - 399.0 / 800, 1.0 - 799.0 / 800
    assert p(fusion, 0.0) == sealed(risks, np.array([0.0]))[0] == low
    assert p(fusion, 0.6) == sealed(risks, np.array([0.6]))[0] == high and p(fusion, 0.9) == high
    for x in (-0.1, 1e-6, 0.30, 0.55, 0.6 - window):
        assert abs(p(fusion, x) - low) < 1e-12, x
    assert p(fusion, 0.30) == pytest.approx(0.50, abs=1.0 / 800 + 1e-12)

    # (b) the band below the upper knot is one straight ramp between the steps; the whole range is monotone.
    band = np.linspace(0.6 - window, 0.6, 401)
    values = np.array([p(fusion, x) for x in band])
    assert np.allclose(values, low + (high - low) * (band - (0.6 - window)) / window, atol=1e-12)
    values = np.array([p(fusion, x) for x in np.linspace(-0.2, 0.8, 2001)])
    assert np.all(np.diff(values) <= 1e-12) and values[-1] == high

    # (c) float noise: the steepest slope is one cluster jump spread over one window.
    bound = 2e-7 * 400.0 / window / 800 * (1.0 + 1e-6) + 1e-15
    for x in (-0.1, 0.3, 0.55, 0.6 - window, 0.6 - window / 2, 0.6, 0.7):
        assert abs(p(fusion, x + 1e-7) - p(fusion, x - 1e-7)) <= bound, x

    # (d) a multi-cluster channel: every validation row keeps exactly the sealed rank; away from the
    #     bands the step is within one rank of it and never on the more extreme side.
    clusters = np.array([0.0] * 500 + [0.2] * 300 + [0.5] * 200 + [0.9] * 100)
    fusion = fitted(clusters)
    assert np.array_equal(fusion.tail_probability(1.0 - clusters[:, None])[:, 0], sealed(clusters, clusters))
    mid = np.array([0.1, 0.35, 0.7])
    forward = fusion.tail_probability(1.0 - mid[:, None])[:, 0]
    assert np.all(0.0 <= forward - sealed(clusters, mid)) and np.all(forward - sealed(clusters, mid) <= 1.0 / 1100 + 1e-15)

    # (e) a dense channel (every value unique): a few ranks at most from the sealed law, and continuous.
    dense = np.linspace(0.0, 1.0, 3000)
    fusion = fitted(dense)
    probe = np.linspace(0.0, 1.0, 1501)
    forward = fusion.tail_probability(1.0 - probe[:, None])[:, 0]
    assert np.max(np.abs(forward - sealed(dense, probe))) * 3000 <= 6.0
    window = fusion._cdf[0]["window"]
    bound = 2e-7 * 6.0 / window / 3000 * (1.0 + 1e-6) + 1e-15
    for x in probe[::150]:
        assert abs(p(fusion, x + 1e-7) - p(fusion, x - 1e-7)) <= bound, x


def test_sazt_missing_ldap_column_defaults_to_on_the_roster_on_both_paths() -> None:
    """Only `subject_ldap_active` missing (off hours, removable media attached): the frame path keeps
    the exemption like the single-request path does, instead of reading the default as 'departed'."""
    from zt_engine.engine.fusion import FusedTrustResult
    from zt_engine.engine.mock_pep import DecisionAction
    from zt_engine.engine.policy_sazt import SAZTPolicyEngine

    policy = SAZTPolicyEngine()
    risky = FusedTrustResult(0.10, 0.0, False)
    rows = [
        {"asset_sensitivity": 1, "action_canonical": "File_Read", "host_class": 1, "exfil_channel_flag": False,
         "subject_role_tier": "Engineer", "is_off_hours": True, "usb_mounted": True}
        for _ in range(3)
    ]
    trust, hard = np.full(3, 0.10), np.zeros(3, dtype=bool)
    step_up = [DecisionAction.STEP_UP_AUTH] * 3
    assert list(policy.evaluate_frame(pd.DataFrame(rows), trust, hard)) == step_up
    assert [policy.evaluate(risky, row) for row in rows] == step_up
    # The same rows with the column present and the account departed: withdrawn on both paths alike.
    departed = [dict(row, subject_ldap_active=False) for row in rows]
    block = [DecisionAction.BLOCK] * 3
    assert list(policy.evaluate_frame(pd.DataFrame(departed), trust, hard)) == block
    assert [policy.evaluate(risky, row) for row in departed] == block


def test_m3_shrinkage_without_one_profiled_user_falls_back_to_role_ratios() -> None:
    """Every user below `min_user_events`: no profile is built and scoring is exactly the unshrunk
    law (instead of indexing an empty profile table)."""
    import torch

    from zt_engine.models.m3_behavior import DEFAULT_SHRINKAGE, M3TrainData, BehaviorTrustModel

    torch.manual_seed(0)
    frame = _synthetic_context_frame(n_users=12, n_events=30, seed=9)  # 29 usable events per user, fewer than 50
    loss = np.ones(len(frame), dtype=bool)
    common = dict(window_size=8, hidden_dim=16, device="cpu")
    shrink = BehaviorTrustModel(bayesian_shrinkage=dict(DEFAULT_SHRINKAGE), **common).fit(
        M3TrainData(df=frame, loss_mask=loss), epochs=1, batch_size=16, seed=0
    )
    plain = BehaviorTrustModel(bayesian_shrinkage={"enabled": False}, **common).fit(
        M3TrainData(df=frame, loss_mask=loss), epochs=1, batch_size=16, seed=0
    )
    assert shrink.shrink is not None and shrink._user_index == {} and shrink._user_stats.shape == (0, 5)
    on, off = shrink.score_frame(frame), plain.score_frame(frame)
    for left, right in (
        (on.trust, off.trust), (on.confidence, off.confidence),
        (on.extras["nll_ratio"], off.extras["nll_ratio"]), (on.extras["deviation_ratio"], off.extras["deviation_ratio"]),
    ):
        assert np.array_equal(left, right)
