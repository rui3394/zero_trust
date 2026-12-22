"""Strict temporal/cold-start splits and train-only `dedicated_owner_pc` & baseline fitting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from zt_engine.models.base import normal_event_mask
from zt_engine.schema import GRAPH_CONTEXT_FIELDS, RoleTier

LOGON_ACTIONS = frozenset({"Logon"})
LOGOFF_ACTIONS = frozenset({"Logoff"})
OFF_HOURS_START = 18
OFF_HOURS_END = 8
CROSS_HOST_WINDOW = pd.Timedelta(hours=24)
USB_WINDOW_24H = pd.Timedelta(hours=24)
USB_WINDOW_7D = pd.Timedelta(days=7)

# Causal host-relationship refresh (past events only; the train-fitted owner table is unchanged).
HOST_TRAILING_WINDOW = 400  # host events looked back on for "who dominates this host now"
HOST_MIN_EVENTS = 20  # less history than this -> relationship unknown
DOMINANT_SHARE = 0.60  # a user holding this share of a host is its (current) main user
STRANGER_SHARE = 0.05  # below this *cumulative* share a user is new to the host

HOST_CLASS_UNKNOWN, HOST_CLASS_OWN, HOST_CLASS_SUP = 0, 1, 2
HOST_CLASS_OTHER_DEDICATED, HOST_CLASS_SHARED = 3, 4
HOST_CLASS_NAMES = {
    HOST_CLASS_UNKNOWN: "unknown",
    HOST_CLASS_OWN: "own",
    HOST_CLASS_SUP: "supervisor",
    HOST_CLASS_OTHER_DEDICATED: "stranger_on_other_dedicated",
    HOST_CLASS_SHARED: "shared_or_established",
}
SHARE_CELLS = 8_000_000  # cells of one `(accounts, positions)` trailing-share block (64 MB) of a host

# Columns produced here in addition to the 6 graph-context fields.
EXTRA_CONTEXT_FIELDS: tuple[str, ...] = (
    "is_weekend",
    "log_time_gap",
    "session_user_mismatch",
    "ldap_absent_streak",
    "host_class",  # see HOST_CLASS_NAMES
    "host_user_cum_share",
    "recent_usb_count_24h",
    "recent_usb_count_7d",
)

# Everything the context stage writes (replaces the ETL placeholder `is_own_host`).
CONTEXT_OUTPUT_COLUMNS: tuple[str, ...] = (
    "is_own_host",
    "host_owner_known",
    "is_sup_host",
    "subject_tree_depth",
    "hour_of_day",
    "is_off_hours",
    "recent_cross_host_count",
    *EXTRA_CONTEXT_FIELDS,
    "cross_domain_flag",
)


@dataclass
class DatasetSplits:
    """Container for strictly separated temporal and cold-start evaluation partitions.

    `train`/`val` contain only users seen during training; `test` contains every user, and
    `unseen_users_test` is its cold-start slice (users whose 2010 events never took part in fitting).
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    unseen_users_test: pd.DataFrame
    unseen_users: frozenset[str] = field(default_factory=frozenset)


def select_unseen_users(roles: pd.Series, *, ratio: float, seed: int) -> frozenset[str]:
    """Stratified (by runtime role tier only, never by labels) random holdout of users."""
    rng = np.random.RandomState(seed)
    total = int(round(len(roles) * ratio))
    counts = roles.value_counts()
    raw = counts * (total / max(len(roles), 1))
    quota = np.floor(raw).astype(int)
    order = (raw - quota).sort_values(ascending=False).index
    quota.loc[order[: total - int(quota.sum())]] += 1
    unseen: list[str] = []
    for tier, count in quota.items():
        users = sorted(roles.index[roles == tier])
        rng.shuffle(users)
        unseen.extend(users[: int(count)])
    return frozenset(unseen)


def make_strict_temporal_split(
    df: pd.DataFrame,
    split_cfg: dict[str, Any],
    *,
    seed: int = 42,
) -> DatasetSplits:
    """Split events chronologically (2010 train/val vs 2011 test) plus 10% Unseen Users holdout.

    No shuffling: a partition is every event whose timestamp falls inside its (inclusive) date range.
    """
    roles = df.groupby("subject_id", observed=True)["subject_role_tier"].first()
    unseen = select_unseen_users(roles, ratio=float(split_cfg.get("unseen_user_ratio", 0.10)), seed=seed)
    is_unseen = df["subject_id"].isin(unseen).to_numpy()
    ts = df["timestamp"]

    def period(key: str) -> np.ndarray:
        start, end = (pd.Timestamp(v) for v in split_cfg[key])
        return ((ts >= start) & (ts < end + pd.Timedelta(days=1))).to_numpy()

    train = df[period("train") & ~is_unseen]
    val = df[period("val") & ~is_unseen]
    test = df[period("test")]
    # Tag partitions so train-only fitters can refuse anything that is not the train split.
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.attrs["split"] = name
    splits = DatasetSplits(
        train=train,
        val=val,
        test=test,
        unseen_users_test=test[is_unseen[period("test")]],
        unseen_users=unseen,
    )
    assert_strict_ordering(splits)
    return splits


def assert_strict_ordering(splits: DatasetSplits) -> None:
    """Fail unless max(train) < min(val) <= max(val) < min(test)."""
    tr, va, te = (part["timestamp"] for part in (splits.train, splits.val, splits.test))
    assert len(tr) and len(va) and len(te), "every partition must be non-empty"
    assert tr.max() < va.min(), "train/val overlap"
    assert va.min() <= va.max() < te.min(), "val/test overlap"


def fit_dedicated_owner_pc(train_df: pd.DataFrame, *, threshold: float = 0.60) -> dict[str, str]:
    """Fit `pc -> owner_user_id` on TRAIN logons only after excluding `ITAdmin` subjects.

    `train_df` must already be the train partition: nothing outside it is read. A PC belongs to a
    (non-admin) user when that user's share of the PC's non-admin `Logon` events reaches `threshold`.
    """
    if "split" in train_df.attrs and train_df.attrs["split"] != "train":
        raise ValueError("dedicated_owner_pc may only be fitted on the train partition")
    logons = train_df[train_df["action_canonical"].isin(LOGON_ACTIONS)]
    logons = logons[logons["subject_role_tier"] != RoleTier.IT_ADMIN.value]
    logons = logons[normal_event_mask(logons)]
    counts = logons.groupby(["host_id", "subject_id"], observed=True).size().rename("n").reset_index()
    counts["share"] = counts["n"] / counts.groupby("host_id", observed=True)["n"].transform("sum")
    top = counts.sort_values(["share", "n"], ascending=False).drop_duplicates("host_id")
    top = top[top["share"] >= threshold]
    return dict(zip(top["host_id"].astype(str), top["subject_id"].astype(str)))


def fit_host_domain_map(train_df: pd.DataFrame, owner_pc_map: dict[str, str]) -> dict[str, str]:
    """Host -> dominant business domain of non-admin train activity (train partition only)."""
    rows = train_df[
        train_df["host_id"].astype(str).isin(owner_pc_map)
        & (train_df["subject_role_tier"] != RoleTier.IT_ADMIN.value)
    ]
    rows = rows[normal_event_mask(rows)]
    counts = rows.groupby(["host_id", "subject_domain"], observed=True).size().rename("n").reset_index()
    top = counts.sort_values("n", ascending=False).drop_duplicates("host_id")
    return dict(zip(top["host_id"].astype(str), top["subject_domain"].astype(str)))


def fit_subject_tree_depth(train_df: pd.DataFrame) -> dict[str, int]:
    """Distance to the org root along supervisor edges observed in the train partition."""
    supervisor = (
        train_df.loc[train_df["subject_supervisor_id"].astype(str) != "", ["subject_id", "subject_supervisor_id"]]
        .drop_duplicates()
        .astype(str)
    )
    parent = dict(zip(supervisor["subject_id"], supervisor["subject_supervisor_id"]))
    users = set(train_df["subject_id"].astype(str))
    depth: dict[str, int] = {}

    def resolve(user: str, chain: list[str]) -> int:
        if user in depth:
            return depth[user]
        sup = parent.get(user)
        if sup is None or sup == user or sup not in users or sup in chain:
            depth[user] = 0
        else:
            depth[user] = 1 + resolve(sup, chain + [user])
        return depth[user]

    for user in sorted(users):
        resolve(user, [user])
    return depth


def fit_train_only_artifacts(train_df: pd.DataFrame, *, owner_threshold: float = 0.60) -> dict[str, Any]:
    """Fit every train-only lookup used for context injection (`dedicated_owner_pc` and friends).

    The frame is copied only when it is not already tagged as the train partition: the tag is what
    `fit_dedicated_owner_pc` checks, so a caller that hands over a private, already-tagged frame (the
    pipeline's train slice) is not charged a second copy of the largest frame of the run.
    """
    if train_df.attrs.get("split") != "train":
        train_df = train_df.copy()
        train_df.attrs["split"] = "train"
    owner_pc_map = fit_dedicated_owner_pc(train_df, threshold=owner_threshold)
    return {
        "owner_pc_map": owner_pc_map,
        "host_domain_map": fit_host_domain_map(train_df, owner_pc_map),
        "tree_depth": fit_subject_tree_depth(train_df),
        "fit_rows": int(len(train_df)),
        "fit_split": "train",
    }


def _causal_session_mismatch(df: pd.DataFrame) -> np.ndarray:
    """Per host: who last logged on. Non-logon events by somebody else are `mismatch`."""
    out = np.zeros(len(df), dtype=bool)
    action = df["action_canonical"].astype(str).to_numpy()
    user = df["subject_id"].astype(str).to_numpy()
    host = df["host_id"].astype(str).to_numpy()
    order = np.argsort(host, kind="stable")
    _, starts = np.unique(host[order], return_index=True)
    starts = list(starts) + [len(order)]
    for a, b in zip(starts, starts[1:]):
        idx = order[a:b]
        current: str | None = None
        for i in idx:
            act = action[i]
            if act == "Logon":
                current = user[i]
            elif act == "Logoff":
                if current == user[i]:
                    current = None
            elif current is not None and current != user[i]:
                out[i] = True
    return out


def _causal_recent_cross_host_count(df: pd.DataFrame, cross_logon: np.ndarray) -> np.ndarray:
    """Number of the subject's cross-host logons inside the trailing 24h window (strictly past)."""
    out = np.zeros(len(df), dtype=np.int32)
    ts = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    user = df["subject_id"].astype(str).to_numpy()
    order = np.lexsort((ts, user))
    _, starts = np.unique(user[order], return_index=True)
    starts = list(starts) + [len(order)]
    window = CROSS_HOST_WINDOW.value
    for a, b in zip(starts, starts[1:]):
        idx = order[a:b]
        cross_ts = ts[idx][cross_logon[idx]]
        if len(cross_ts) == 0:
            continue
        lo = np.searchsorted(cross_ts, ts[idx] - window, side="right")
        hi = np.searchsorted(cross_ts, ts[idx], side="left")
        out[idx] = hi - lo
    return out


def _causal_usb_trailing_counts(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-user count of `usb_mounted` events in trailing `[t - 24h, t]` and `[t - 7d, t]` (causal).

    Counts include the current event if it is a mount, and strictly exclude any event after `t`.
    """
    n = len(df)
    c24 = np.zeros(n, dtype=np.int32)
    c7d = np.zeros(n, dtype=np.int32)
    if n == 0 or "usb_mounted" not in df.columns:
        return c24, c7d
    usb = df["usb_mounted"].fillna(False).to_numpy(dtype=bool)
    if not usb.any():
        return c24, c7d
    ts = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    user = df["subject_id"].astype(str).to_numpy()
    order = np.lexsort((ts, user))
    u_sorted = user[order]
    starts = np.flatnonzero(np.r_[True, u_sorted[1:] != u_sorted[:-1]])
    bounds = np.r_[starts, len(order)]
    w24 = USB_WINDOW_24H.value
    w7d = USB_WINDOW_7D.value
    for a, b in zip(bounds, bounds[1:]):
        idx = order[a:b]
        usb_ts = ts[idx][usb[idx]]
        if len(usb_ts) == 0:
            continue
        cur_ts = ts[idx]
        # Strictly causal half-open window `(cur_ts - window, cur_ts]` (exact 24h / 7d span).
        hi = np.searchsorted(usb_ts, cur_ts, side="right")
        c24[idx] = hi - np.searchsorted(usb_ts, cur_ts - w24, side="right")
        c7d[idx] = hi - np.searchsorted(usb_ts, cur_ts - w7d, side="right")
    return c24, c7d


def _time_context(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    hour = ts.dt.hour.to_numpy()
    weekday = ts.dt.dayofweek.to_numpy()
    gap = ts.sub(df.groupby("subject_id", observed=True)["timestamp"].shift(1)).dt.total_seconds().to_numpy()
    return pd.DataFrame(
        {
            "hour_of_day": hour.astype("int8"),
            "is_off_hours": (hour < OFF_HOURS_END) | (hour >= OFF_HOURS_START) | (weekday >= 5),
            "is_weekend": weekday >= 5,
            "log_time_gap": np.nan_to_num(np.log1p(gap) / 6.0, nan=0.0).astype("float32"),
        },
        index=df.index,
    )


def _causal_ldap_absent_streak(df: pd.DataFrame) -> np.ndarray:
    """Consecutive months (ending at this event's month) the subject was absent from the LDAP roster.

    Streaming over the subject's own past only: an event that is active resets the streak, an
    inactive event in a new month extends it. A single roster-less month is common right after a
    normal departure and must not be treated as a compromised account.
    """
    streak = np.ones(len(df), dtype=np.int8)
    active = df["subject_ldap_active"].to_numpy(dtype=bool)
    month = (df["timestamp"].dt.year * 12 + df["timestamp"].dt.month).to_numpy()
    user = df["subject_id"].astype(str).to_numpy()
    order = np.lexsort((df["timestamp"].to_numpy(), user))
    _, starts = np.unique(user[order], return_index=True)
    starts = list(starts) + [len(order)]
    for a, b in zip(starts, starts[1:]):
        idx = order[a:b]
        prev_month, prev_streak, prev_active = -1, 0, True
        for i in idx:
            if active[i]:
                streak[i] = 0
            elif month[i] != prev_month and not prev_active:
                streak[i] = prev_streak + 1
            prev_month, prev_streak, prev_active = month[i], streak[i], active[i]
    return streak


def _causal_host_relations(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per event, from the host's *past* events only: who is active on this host.

    - `own_share`: the subject's share of the host's trailing `HOST_TRAILING_WINDOW` events
    - `cum_share`: the subject's cumulative share of everything ever seen on the host
    - `other_dom`: some other user holds >= `DOMINANT_SHARE` of the trailing window
    - `sup_dom`: the subject's supervisor holds >= `DOMINANT_SHARE` of the trailing window
    - `enough`: the host has at least `HOST_MIN_EVENTS` of past events
    """
    ts = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    host = df["host_id"].astype(str).to_numpy()
    user = df["subject_id"].astype(str).to_numpy()
    sup = df["subject_supervisor_id"].astype(str).to_numpy()
    order = np.lexsort((ts, host))
    h_sorted, u_sorted, s_sorted = host[order], user[order], sup[order]
    starts = np.flatnonzero(np.r_[True, h_sorted[1:] != h_sorted[:-1]])
    bounds = np.r_[starts, len(order)]
    n = len(df)
    out = {
        "own_share": np.zeros(n),
        "cum_share": np.zeros(n),
        "other_dom": np.zeros(n, dtype=bool),
        "sup_dom": np.zeros(n, dtype=bool),
        "enough": np.zeros(n, dtype=bool),
    }
    for a, b in zip(bounds, bounds[1:]):
        pos = np.arange(a, b)
        length = b - a
        actors, inv = np.unique(u_sorted[a:b], return_inverse=True)
        total = np.minimum(pos - a, HOST_TRAILING_WINDOW)
        # Each actor's positions on the host: the per-position window counts are searchsorted on these
        # and never depend on how the positions are grouped, so the host is processed in slices of at
        # most `SHARE_CELLS / actors` positions. One `(actors, length)` matrix for a shared lab PC
        # (thousands of accounts, hundreds of thousands of events) would otherwise take gigabytes.
        positions = [pos[inv == k] for k in range(len(actors))]
        cum = np.zeros(length)
        for k, idx in enumerate(positions):
            cum[inv == k] = np.arange(len(idx))
        rows = order[a:b]
        out["cum_share"][rows] = cum / np.maximum(pos - a, 1)
        out["enough"][rows] = total >= HOST_MIN_EVENTS
        s_host = s_sorted[a:b]
        where = np.minimum(np.searchsorted(actors, s_host), len(actors) - 1)
        matched = (actors[where] == s_host) & (s_host != "")
        block = max(1, min(length, -(-SHARE_CELLS // len(actors))))
        for start in range(0, length, block):
            stop = min(start + block, length)
            at, window = pos[start:stop], total[start:stop]
            column = np.arange(stop - start)
            shares = np.zeros((len(actors), stop - start))
            for k, idx in enumerate(positions):
                # actor events inside the trailing window (positions p - window < q < p)
                # actor events q with pos - window <= q < pos (idx >= a, so the lower bound is exact)
                inside = np.searchsorted(idx, at, "left") - np.searchsorted(idx, at - HOST_TRAILING_WINDOW, "left")
                shares[k] = inside / np.maximum(window, 1)
            rows_b = rows[start:stop]
            out["own_share"][rows_b] = shares[inv[start:stop], column]
            if len(actors) > 1:
                others = shares.copy()
                others[inv[start:stop], column] = 0.0
                out["other_dom"][rows_b] = others.max(axis=0) >= DOMINANT_SHARE
            hit = matched[start:stop]
            supervisor_share = np.zeros(stop - start)
            supervisor_share[hit] = shares[where[start:stop][hit], column[hit]]
            out["sup_dom"][rows_b] = supervisor_share >= DOMINANT_SHARE
    return out


def _host_classes(df: pd.DataFrame, owner_pc_map: dict[str, str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Classify each event's subject-host relationship.

    The train-only `dedicated_owner_pc` table decides ownership when it has an entry. A causal
    refresh over the stream's own past covers what the table cannot know: users with no fitted
    entry (new / held-out employees), hosts with no fitted owner, and PCs that changed hands.
    """
    train_owner = df["host_id"].astype(str).map(owner_pc_map)
    has_train_owner = train_owner.notna().to_numpy()
    subject = df["subject_id"].astype(str).to_numpy()
    supervisor = df["subject_supervisor_id"].astype(str).to_numpy()
    rel = _causal_host_relations(df)
    own = (has_train_owner & (train_owner.fillna("").to_numpy() == subject)) | (
        rel["enough"] & (rel["own_share"] >= DOMINANT_SHARE)
    )
    sup_host = ~own & rel["enough"] & rel["sup_dom"] & (supervisor != "")
    stranger = rel["cum_share"] < STRANGER_SHARE
    other_dedicated = ~own & ~sup_host & rel["enough"] & rel["other_dom"] & stranger
    shared = ~own & ~sup_host & rel["enough"] & ~other_dedicated
    host_class = np.select([own, sup_host, other_dedicated, shared], [1, 2, 3, 4], default=0).astype("int8")
    return host_class, {"own": own, "sup_host": sup_host, "cum_share": rel["cum_share"]}


def _finalize_context(df: pd.DataFrame) -> pd.DataFrame:
    host_class, rel = _host_classes(df, df.attrs.get("_owner_map", {}))
    subject = df["subject_id"].astype(str)
    own = rel["own"]
    usb_24h, usb_7d = _causal_usb_trailing_counts(df)
    ctx = pd.DataFrame(
        {
            "host_owner_known": host_class != HOST_CLASS_UNKNOWN,
            "is_sup_host": rel["sup_host"],
            "subject_tree_depth": subject.map(df.attrs.get("_depth_map", {})).fillna(0).astype("int8").to_numpy(),
            "host_class": host_class,
            "host_user_cum_share": rel["cum_share"].astype("float32"),
            "session_user_mismatch": _causal_session_mismatch(df),
            "ldap_absent_streak": _causal_ldap_absent_streak(df),
            "recent_usb_count_24h": usb_24h,
            "recent_usb_count_7d": usb_7d,
        },
        index=df.index,
    )
    ctx = pd.concat([ctx, _time_context(df)], axis=1)
    not_own_known = (host_class != HOST_CLASS_OWN) & (host_class != HOST_CLASS_UNKNOWN)
    ctx["recent_cross_host_count"] = _causal_recent_cross_host_count(
        df, (df["action_canonical"].astype(str) == "Logon").to_numpy() & not_own_known
    )
    # Never end up with two columns of the same name (the caller may pass an already injected frame).
    stale = [c for c in CONTEXT_OUTPUT_COLUMNS if c != "cross_domain_flag" and c in df.columns]
    df = df.drop(columns=stale, errors="ignore")
    out = pd.concat([df, ctx], axis=1)
    assert out.columns.is_unique
    out["is_own_host"] = pd.array(own, dtype="boolean")
    # Where the train-only host-domain table has an entry it replaces the ETL a-priori
    # placeholder; otherwise the causal value already stored on the row is kept.
    host_domain = df["host_id"].astype(str).map(df.attrs.get("_host_domain_map", {}))
    known_domain = host_domain.notna().to_numpy()
    out["cross_domain_flag"] = (
        out["cross_domain_flag"].astype(bool).to_numpy() if "cross_domain_flag" in out else np.zeros(len(out), dtype=bool)
    )
    out.loc[known_domain, "cross_domain_flag"] = (
        host_domain[known_domain] != df["subject_domain"].astype(str)[known_domain]
    ).to_numpy()
    out["cross_domain_flag"] = out["cross_domain_flag"].astype(bool)
    return out


def apply_train_fitted_context(
    df: pd.DataFrame,
    owner_pc_map: dict[str, str],
    *,
    baseline_stats: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Inject `is_own_host` and graph-derived context features using train-fitted artifacts only.

    `df` must be the full chronological stream (all users, all periods): the injected features are
    strictly causal streaming states, so an event only ever sees its own past.

    The result is chronological with a fresh `RangeIndex`: every causal pass below reorders the frame
    anyway, so the caller gets the copy that sort makes and never needs a second one.
    """
    stats = baseline_stats or {}
    ordered = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    ordered.attrs["_owner_map"] = dict(owner_pc_map)
    ordered.attrs["_host_domain_map"] = dict(stats.get("host_domain_map", {}))
    ordered.attrs["_depth_map"] = dict(stats.get("tree_depth", {}))
    return _finalize_context(ordered)


def apply_causal_context_spedia(df: pd.DataFrame) -> pd.DataFrame:
    """Label-free causal context for the zero-shot target domain (no CERT labels or future used).

    There is no fitted owner table here, so host relationships come purely from the stream's past.
    """
    ordered = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    roles = ordered.groupby("subject_id", observed=True)["subject_role_tier"].first()
    depth = {str(user): (0 if tier == RoleTier.IT_ADMIN.value else 1) for user, tier in roles.items()}
    return apply_train_fitted_context(ordered, {}, baseline_stats={"tree_depth": depth})


__all__ = [
    "CONTEXT_OUTPUT_COLUMNS",
    "DatasetSplits",
    "EXTRA_CONTEXT_FIELDS",
    "GRAPH_CONTEXT_FIELDS",
    "HOST_CLASS_NAMES",
    "apply_causal_context_spedia",
    "apply_train_fitted_context",
    "assert_strict_ordering",
    "fit_dedicated_owner_pc",
    "fit_host_domain_map",
    "fit_subject_tree_depth",
    "fit_train_only_artifacts",
    "make_strict_temporal_split",
    "select_unseen_users",
]
