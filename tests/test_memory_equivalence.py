"""Equivalence contracts of the memory governance (Phase-2 P1, Step 2).

Every change made to fit the 4,000-user stream into 12.7 GB must leave the sealed V2.0 numbers
bit-identical: the joint channel scores in passes, the forest walk sums path lengths per chunk of
rows, and the per-row reason lists are built on demand. Each test pins one of them to exact equality.
"""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_anti_leakage import _six_channel_frame, _small_config  # noqa: E402
from zt_engine.models import m6_joint  # noqa: E402
from zt_engine.models.base import FrameScores, LazyReasons  # noqa: E402
from zt_engine.models.m6_joint import NONADMIN_BUCKET, WALK_ROWS, WALK_WIDE_ROWS, JointIsolationModel, _walk  # noqa: E402


def _fitted_joint(rows: int, *, use_random_proj: bool = False):
    """A fitted joint model plus `rows` probe rows with causal states (the anti-leakage fixture)."""
    import zt_engine.pipeline as pipeline_module

    train = pipeline_module.prepare_cert(_six_channel_frame(), _small_config()).splits.train.reset_index(drop=True)
    rng = np.random.RandomState(0)

    def states(n: int) -> np.ndarray:
        s = rng.normal(size=(n, 16)).astype(np.float32)
        return s / np.linalg.norm(s, axis=1, keepdims=True)

    model = JointIsolationModel(seed=42, use_random_proj=use_random_proj).fit(train, state_vec=states(len(train)))
    reps = -(-rows // len(train))
    probe = pd.concat([train] * reps, ignore_index=True).iloc[:rows]
    return model, model.columns_of(probe), states(len(probe))


def test_walk_sums_path_lengths_per_chunk_bit_identically_to_the_wide_path() -> None:
    model, columns, states = _fitted_joint(3 * WALK_ROWS + 7)  # three full chunks and a remainder
    block = model._block(columns, states, model.buckets[NONADMIN_BUCKET])
    forest = model.buckets[NONADMIN_BUCKET].forest
    chunked = _walk(forest, block)
    # The wide path (every tree at once) on each small piece is the reference the online path uses.
    pieces = [_walk(forest, block[start : start + WALK_WIDE_ROWS]) for start in range(0, len(block), WALK_WIDE_ROWS)]
    wide = np.concatenate(pieces)
    assert len(chunked) == len(block) and np.isfinite(chunked).all()
    assert np.array_equal(chunked, wide)
    assert not np.array_equal(chunked[:WALK_ROWS], chunked[WALK_ROWS : 2 * WALK_ROWS])


@pytest.mark.parametrize("use_random_proj", [False, True])  # the projections add per-sample LayerNorm columns
def test_joint_scoring_in_passes_is_bit_identical_to_a_single_pass(monkeypatch: pytest.MonkeyPatch, use_random_proj: bool) -> None:
    model, columns, states = _fitted_joint(1_500, use_random_proj=use_random_proj)
    single = model.score_columns(columns, state_vec=states)
    monkeypatch.setattr(m6_joint, "SCORE_ROWS", 700)  # 700 + 700 + 100 rows per bucket
    passed = model.score_columns(columns, state_vec=states)
    assert np.array_equal(single.trust, passed.trust) and np.array_equal(single.confidence, passed.confidence)
    assert np.array_equal(single.extras["isolation_score"], passed.extras["isolation_score"])
    assert np.array_equal(single.extras["tail_quantile"], passed.extras["tail_quantile"])


def test_lazy_reasons_reads_like_a_list_of_lists() -> None:
    reasons = LazyReasons(5)
    assert len(reasons) == 4 + 1 and list(reasons) == [[], [], [], [], []] and reasons == [[]] * 5
    reasons[1].append("a")
    reasons[-1].append("b")
    assert reasons[1] == ["a"] and reasons[4] == ["b"] and reasons[1] is reasons[1]
    assert reasons[1:3] == [["a"], []] and list(reasons) == [[], ["a"], [], [], ["b"]]
    assert reasons == [[], ["a"], [], [], ["b"]] and reasons != [[]] * 5 and reasons != [[], ["a"], [], [], ["b"], []]
    with pytest.raises(IndexError):
        reasons[5]
    with pytest.raises(TypeError):
        reasons[1.5]
    assert "with_reasons=2" in repr(reasons)


def test_frame_scores_build_reasons_on_demand_and_keep_well_sized_lists() -> None:
    scores = FrameScores(np.zeros(3), np.ones(3), None)
    assert isinstance(scores.reasons, LazyReasons) and scores.hard_gate.tolist() == [False] * 3
    scores.add_reason(np.array([True, False, True]), "x")
    assert scores.reasons[0] == ["x"] == scores.reasons[2] and scores.reasons[1] == []
    kept = [["seed"]]
    assert FrameScores(np.zeros(1), np.ones(1), None, kept).reasons is kept
    assert isinstance(FrameScores(np.zeros(2), np.ones(2), None, [["only"]]).reasons, LazyReasons)  # mis-sized: rebuilt
    assert FrameScores(np.zeros(1), np.ones(1), None, LazyReasons(1)).reasons == [[]]


def test_fusion_laws_applied_block_by_block_match_the_whole_frame() -> None:
    import zt_engine.pipeline as pipeline_module
    from zt_engine.engine.fusion import fuse_frame_scores

    pipe = pipeline_module.TrustPipeline(_small_config()).fit(pipeline_module.prepare_cert(_six_channel_frame(), _small_config()))
    rng = np.random.RandomState(0)
    trust = rng.uniform(0.0, 1.0, size=(2_500, len(pipe.active_models)))
    confidence = rng.uniform(0.0, 1.0, size=trust.shape)
    trust[:40], confidence[40:80] = 0.0, 1.0  # saturated values right at the first block boundary
    rows = 1_000  # two full blocks and a remainder
    assert np.array_equal(pipe._fuse_law(trust, confidence), pipe.fusion.fuse(trust, confidence))
    assert np.array_equal(pipeline_module._by_rows(pipe.fusion.fuse, trust, confidence, rows=rows), pipe.fusion.fuse(trust, confidence))
    reference = fuse_frame_scores(
        {name: FrameScores(trust[:, i], confidence[:, i], np.zeros(len(trust), dtype=bool)) for i, name in enumerate(pipe.active_models)}
    )["uncertainty"]
    assert np.array_equal(pipe._uncertainty(trust, confidence), reference)
    assert np.array_equal(pipeline_module._by_rows(pipe._uncertainty, trust, confidence, rows=rows), reference)
    assert reference.min() == 0.0 and reference.max() > 0.8  # the probe really spans the law


def test_m3_risk_laws_in_passes_are_bit_identical_to_the_whole_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    import zt_engine.models.m3_behavior as m3

    rng = np.random.RandomState(0)
    n = 2 * m3.RISK_ROWS + 11  # two passes and a remainder
    nll = rng.gamma(2.0, 0.5, size=(n, len(m3.HEADS))).astype(np.float32)
    unseen = rng.rand(n) < 0.2
    ref_nll = np.linspace(0.3, 1.2, len(m3.HEADS))
    risk, ratio, weights = m3.weighted_risk(nll, unseen, ref_nll)
    # The law on the whole frame at once is the reference (what ran before the passes existed).
    whole = np.repeat(m3.HEAD_WEIGHTS[None, :], n, axis=0)
    whole[unseen, 0] = 0.0
    whole = whole / whole.sum(axis=1, keepdims=True)
    assert np.array_equal(ratio, np.asarray(nll, dtype=np.float64) / np.maximum(ref_nll, 1e-6))
    assert np.array_equal(weights, whole) and np.array_equal(risk, (whole * ratio).sum(axis=1))
    assert 0 < int(unseen.sum()) < n  # both head layouts are exercised

    # The shrunk deviation / NLL z-laws: a model whose tables are set by hand, so that most rows are
    # profiled and every branch (seen / unprofiled subject, known / unknown role) is covered.
    model = m3.BehaviorTrustModel(causal_only=True, hidden_dim=16, bayesian_shrinkage=m3.DEFAULT_SHRINKAGE)
    users = [f"U{i:03d}" for i in range(40)]
    proto = rng.normal(size=(len(users), 16))
    model._user_proto = proto / np.linalg.norm(proto, axis=1, keepdims=True)
    stats = rng.uniform(0.1, 0.5, size=(len(users), 5))
    stats[:, 0] = rng.randint(50, 500, size=len(users))
    model._user_stats, model.user_count = stats, {u: int(s) for u, s in zip(users, stats[:, 0])}
    model._user_index = {user: i for i, user in enumerate(users)}
    model.ref_nll, model.ref_dev = ref_nll, {"Employee": 0.2, "ITAdmin": 0.3}
    model.shrink = {
        "dev_loc": {"Employee": 0.1, "ITAdmin": 0.15}, "dev_scale": {"Employee": 0.05, "ITAdmin": 0.07},
        "nll_loc": {"Employee": 0.9}, "nll_scale": {"Employee": 0.3}, "global_dev": (0.12, 0.06), "global_nll": (1.0, 0.4),
    }
    rows, n = 1_000, 2_500
    nll = rng.gamma(2.0, 0.5, size=(n, len(m3.HEADS))).astype(np.float32)
    dev = rng.gamma(2.0, 0.1, size=n).astype(np.float32)
    states = rng.normal(size=(n, 16)).astype(np.float32)
    unseen = rng.rand(n) < 0.3
    roles_str = rng.choice(["Employee", "ITAdmin", "Vendor"], n)  # `Vendor` has no table entry
    subjects = rng.choice(users + ["stranger"], n)
    single = model.risk_terms(nll, dev, states, unseen, roles_str, subjects)
    with monkeypatch.context() as patched:
        patched.setattr(m3, "RISK_ROWS", rows)  # 1,000 + 1,000 + 500 rows
        passed = model.risk_terms(nll, dev, states, unseen, roles_str, subjects)
    assert all(np.array_equal(a, b) for a, b in zip(single, passed))
    assert single[1].min() >= 0 and single[1].std() > 0 and not np.array_equal(single[0][: rows], single[0][rows : 2 * rows])
    for i in (0, rows - 1, rows, n - 1):  # the single-request path: one row agrees with its batch value
        one = model.risk_terms(nll[i : i + 1], dev[i : i + 1], states[i : i + 1], unseen[i : i + 1], roles_str[i : i + 1], subjects[i : i + 1])
        assert one[0][0] == single[0][i] and one[1][0] == single[1][i]

    keys = np.array(["b", "a", "c", "a", None, "b"], dtype=object)
    table = {"a": 1.5, "c": np.float64(2.25)}
    by_key = m3.RowLookup(keys)
    assert np.array_equal(by_key(table, -1.0), np.array([table.get(key, -1.0) for key in keys], dtype=np.float64))
    assert by_key(table, 7, dtype=np.int64).tolist() == [7, 1, 2, 1, 7, 7]  # a missing key takes the default


def test_m5_forest_scores_in_passes_are_bit_identical_to_the_whole_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    import zt_engine.models.m5_context as m5
    import zt_engine.pipeline as pipeline_module

    train = pipeline_module.prepare_cert(_six_channel_frame(), _small_config()).splits.train.reset_index(drop=True)
    model = m5.ContextTrustModel(seed=42).fit(train)
    reps = -(-12_500 // len(train))
    columns = model.columns_of(pd.concat([train] * reps, ignore_index=True).iloc[:12_500])
    whole = model.forest_scores(model._matrix(columns))  # sklearn's path: the frame is above 4,096 rows
    # 5,000 + 5,000 + 2,500 rows: the short remainder would take the single-request walk, so it is merged.
    passed = model.forest_scores_in_passes(columns, rows=5_000)
    assert np.array_equal(whole, passed) and len(passed) == 12_500
    with monkeypatch.context() as patched:
        patched.setattr(m5, "FOREST_ROWS", 5_000)
        assert np.array_equal(model.score_columns(columns).extras["isolation_score"], whole)
    small = {key: values[:3_000] for key, values in columns.items()}  # below 4,096 rows: the walk on both sides
    assert np.array_equal(model.forest_scores_in_passes(small, rows=700), model.forest_scores(model._matrix(small)))


def _naive_host_relations(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Brute-force reference: for every event, count the host's actors in its trailing window."""
    from zt_engine.data.splits import DOMINANT_SHARE, HOST_MIN_EVENTS, HOST_TRAILING_WINDOW

    n = len(frame)
    out = {k: np.zeros(n) for k in ("own_share", "cum_share")}
    out.update({k: np.zeros(n, dtype=bool) for k in ("other_dom", "sup_dom", "enough")})
    order = np.argsort(frame["timestamp"].to_numpy(), kind="stable")
    for host in sorted(set(frame["host_id"])):
        rows = order[frame["host_id"].to_numpy()[order] == host]
        users, sups = frame["subject_id"].to_numpy()[rows], frame["subject_supervisor_id"].to_numpy()[rows]
        seen = np.zeros(len(rows))
        for p in range(len(rows)):
            lo = max(0, p - HOST_TRAILING_WINDOW)
            window = users[lo:p]
            counts = {u: int((window == u).sum()) for u in set(window)}
            total = min(p, HOST_TRAILING_WINDOW)
            own = counts.get(users[p], 0) / max(total, 1)
            out["own_share"][rows[p]] = own
            out["other_dom"][rows[p]] = any(c / max(total, 1) >= DOMINANT_SHARE for u, c in counts.items() if u != users[p])
            out["sup_dom"][rows[p]] = sups[p] != "" and counts.get(sups[p], 0) / max(total, 1) >= DOMINANT_SHARE
            out["enough"][rows[p]] = total >= HOST_MIN_EVENTS
            seen[p] = (users[:p] == users[p]).sum()  # the actor's earlier events on the host, itself excluded
        out["cum_share"][rows] = seen / np.maximum(np.arange(len(rows)), 1)
    return out


def test_host_relations_in_share_blocks_match_the_brute_force_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    import zt_engine.data.splits as splits

    rng = np.random.RandomState(7)
    # A shared lab PC (60 accounts, 4,000 events, the busiest account holding 65% of the traffic),
    # a supervisor's PC visited by two reports, and a single-user dedicated PC.
    rows, base = [], pd.Timestamp("2010-01-04 08:00:00")
    for i in range(4_000):
        user = f"lab{0 if rng.rand() < 0.65 else rng.randint(1, 60):02d}"
        rows.append((base + pd.Timedelta(minutes=i), "PC-LAB", user, ""))
    for i in range(600):
        rows.append((base + pd.Timedelta(minutes=i), "PC-BOSS", "boss" if i % 3 else ("eng1" if i % 2 else "eng2"), ""))
    for i in range(300):
        rows.append((base + pd.Timedelta(minutes=i), "PC-SOLO", "solo", "boss"))
    frame = pd.DataFrame(rows, columns=["timestamp", "host_id", "subject_id", "subject_supervisor_id"])
    frame["subject_supervisor_id"] = np.where(frame["subject_id"].isin(["eng1", "eng2", "solo"]), "boss", "")
    frame = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)  # arrival order is not chronological

    expected = _naive_host_relations(frame)
    full = splits._causal_host_relations(frame)  # the default: every host in a single block
    with monkeypatch.context() as patched:
        patched.setattr(splits, "SHARE_CELLS", 40_000)  # the lab PC needs 60 x 4,000 cells: six blocks
        blocked = splits._causal_host_relations(frame)
    for key in expected:
        assert np.array_equal(blocked[key], expected[key]), key
        assert np.array_equal(blocked[key], full[key]), key
    assert int(blocked["other_dom"].sum()) > 500 and int(blocked["sup_dom"].sum()) > 100 and blocked["own_share"].max() > 0.9
