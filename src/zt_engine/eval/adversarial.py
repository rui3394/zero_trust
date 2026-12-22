"""Adversarial robustness on the canonical stream: training-data poisoning and EG6 cover / slow evasion.

Every operator edits the canonical 12-field frame *before* `prepare_cert`, so host ownership, the
causal context, M3's sequences, M6 and the session-risk accumulator are recomputed on the manipulated
stream exactly as they would be in deployment; no derived feature is patched by hand.

Poisoning - threat model: a disguised rehearsal. During the training period an insider turns a
fraction `ratio` of *their own* training-period events into attack-shaped ones: the content (source,
action, host, asset, export channel) of their answer-keyed events, carried at their own
timestamps, so the attack is rehearsed inside the normal rhythm of their day. No label is touched:
the poisoned rows sit in the training stream as ordinary events, which is all an unsupervised
detector ever sees. Two variants:
* `poison_seen_insiders`: every insider whose account took part in training and who has keyed test
  events is poisoned at once, so one fit per ratio serves all of them. A cold-start insider has no
  training footprint and can poison nothing.
* `poison_global`: a fraction of every seen user's training-period events is replaced by attack
  content drawn from all keyed events (an organisation-wide contamination).
`ratio` is relative to the insider's own training-period events. 5% is the trim line of M3's personal
reference (`bayesian_shrinkage.trim_q = 0.95`): a curve through 1, 2, 5, 10% crosses it.

Evasion - GIDS-Eval EG6 (cover / slow): at test time the attack is made to look like routine work.
* `slow`: an insider's keyed events are spread one per step (a day by default) at their own clock
  times, so nothing bursts; a campaign that would outrun the test period gets the largest step
  that fits.
* `cover`: events copied from the same account's benign test-period rows are inserted around every
  keyed event (minutes before and after), so the keyed events are a minority of their window.
The answer key is kept: the keyed events are the same positives, only their times change, and the
cover rows are negatives - which is what the attacker wants them to be.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from zt_engine.etl import build_parquet
from zt_engine.models.base import insider_identity
from zt_engine.pipeline import held_out_users, period_mask

# What a poisoned carrier row takes over from the attack event it rehearses. Everything derived
# (ownership, cross-domain, context, USB state) is recomputed from the stream afterwards.
CONTENT_FIELDS: tuple[str, ...] = (
    "source_type", "action_canonical", "host_id", "asset_id", "asset_sensitivity", "exfil_channel_flag", "usb_mounted",
)
CONDITION_SETS: dict[str, tuple[str, ...]] = {
    "main": ("clean", "poison:0.01", "poison:0.02", "poison:0.05", "poison:0.10"),
    "appendix": ("global:0.01", "global:0.03", "global:0.05"),
    "evasion": ("evade:slow", "evade:cover", "evade:slow+cover"),
}


def _test_end(config: dict[str, Any]) -> pd.Timestamp:
    """First instant beyond the test period (the bound `prepare_cert` cuts the stream at)."""
    return pd.Timestamp(config["split"]["test"][1]) + pd.Timedelta(days=1)


def keyed_test_mask(frame: pd.DataFrame, config: dict[str, Any]) -> np.ndarray:
    """Answer-keyed events of the test period."""
    return period_mask(frame["timestamp"], config["split"]["test"]) & frame["eval_is_malicious_event"].to_numpy(dtype=bool)


def seen_test_insiders(frame: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Insiders with keyed test events whose own account took part in training (not held out)."""
    who = set(insider_identity(frame)[keyed_test_mask(frame, config)])
    held_out = set(held_out_users(frame, config))
    return sorted(user for user in who if user not in held_out)


def _train_benign_mask(frame: pd.DataFrame, config: dict[str, Any]) -> np.ndarray:
    """Training-period rows that are neither keyed nor inside a public insider window: the carriers."""
    window = frame["eval_is_insider_window"].to_numpy(dtype=bool) if "eval_is_insider_window" in frame else np.zeros(len(frame), dtype=bool)
    return period_mask(frame["timestamp"], config["split"]["train"]) & ~frame["eval_is_malicious_event"].to_numpy(dtype=bool) & ~window


def _overwrite(frame: pd.DataFrame, rows: np.ndarray, content: pd.DataFrame) -> None:
    for field in CONTENT_FIELDS:
        frame.loc[frame.index[rows], field] = content[field].to_numpy()


def poison_seen_insiders(frame: pd.DataFrame, config: dict[str, Any], ratio: float, *, seed: int = 42) -> dict[str, Any]:
    """Turn `ratio` of every seen test insider's training-period events into rehearsals of their own attack.

    The carriers are spread evenly over the insider's training period (a patient insider does not
    rehearse in one week); the attack content is drawn from the insider's keyed events with a fixed
    seed. The frame is modified in place; the returned record says what was done to whom.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"ratio must lie in (0, 1), got {ratio}")
    rng = np.random.RandomState(seed)
    insider = insider_identity(frame)
    subject = frame["subject_id"].astype(str).to_numpy()
    malicious = frame["eval_is_malicious_event"].to_numpy(dtype=bool)
    carriers_all = _train_benign_mask(frame, config)
    record: dict[str, Any] = {"mode": "seen_insiders", "ratio": ratio, "insiders": {}}
    for user in seen_test_insiders(frame, config):
        pool = frame[malicious & (insider == user)]
        rows = np.flatnonzero(carriers_all & (subject == user))
        count = int(round(ratio * len(rows)))
        if len(pool) and count:
            picks = rows[np.linspace(0, len(rows) - 1, count).round().astype(int)]
            _overwrite(frame, picks, pool.iloc[rng.randint(0, len(pool), count)])
        record["insiders"][user] = {"train_events": int(len(rows)), "poisoned": int(count) if len(pool) else 0, "keyed_test_events": int(len(pool))}
    record["poisoned_rows"] = int(sum(item["poisoned"] for item in record["insiders"].values()))
    return record


def poison_global(frame: pd.DataFrame, config: dict[str, Any], ratio: float, *, seed: int = 42) -> dict[str, Any]:
    """Replace `ratio` of every seen user's training-period events by attack content drawn from all keyed events."""
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"ratio must lie in (0, 1), got {ratio}")
    rng = np.random.RandomState(seed)
    is_held_out = frame["subject_id"].astype(str).isin(set(held_out_users(frame, config))).to_numpy()
    rows = np.flatnonzero(_train_benign_mask(frame, config) & ~is_held_out)
    pool = frame[frame["eval_is_malicious_event"].to_numpy(dtype=bool)]
    count = int(round(ratio * len(rows))) if len(pool) else 0
    if count:
        picks = np.sort(rng.choice(rows, size=count, replace=False))
        _overwrite(frame, picks, pool.iloc[rng.randint(0, len(pool), count)])
    return {"mode": "global", "ratio": ratio, "carriers": int(len(rows)), "poisoned_rows": int(count), "pool": int(len(pool))}


def evade_slow(frame: pd.DataFrame, config: dict[str, Any], *, step: str = "1D") -> dict[str, Any]:
    """Spread every test insider's keyed events one per `step` at their own clock times (in place)."""
    gap = pd.Timedelta(step)
    keyed = keyed_test_mask(frame, config)
    insider = insider_identity(frame)
    ts = frame["timestamp"]
    record: dict[str, Any] = {"mode": "slow", "step": step, "insiders": {}}
    for user in sorted(set(insider[keyed])):
        rows = np.flatnonzero(keyed & (insider == user))
        rows = rows[np.argsort(ts.iloc[rows].to_numpy(), kind="mergesort")]
        times = pd.DatetimeIndex(ts.iloc[rows].to_numpy()).astype("datetime64[ns]")
        entry: dict[str, Any] = {"events": int(len(rows))}
        if len(rows) >= 2:
            clock = times - times.normalize()  # each event keeps its own time of day
            # The last event must stay inside the test period: one step per event, as long as it fits.
            room = (_test_end(config) - pd.Timedelta(seconds=1) - times[0].normalize() - clock.max()) / (len(rows) - 1)
            # ... in whole minutes, never faster than one event a minute.
            spacing = max(min(gap, room).floor("min"), pd.Timedelta(minutes=1))
            # Integer nanoseconds throughout: a float detour through seconds would smear the clock times.
            moved = (
                times[0].normalize().value + np.arange(len(rows), dtype=np.int64) * spacing.value
                + (times - times.normalize()).asi8
            )
            moved = np.maximum.accumulate(moved)  # monotone even in a step shorter than a day
            frame.loc[frame.index[rows], "timestamp"] = pd.to_datetime(moved)
            entry.update(
                span_hours_before=float((times[-1] - times[0]) / pd.Timedelta(hours=1)),
                span_hours_after=float((moved[-1] - moved[0]) / 3.6e12),
                spacing_hours=float(spacing / pd.Timedelta(hours=1)),
            )
        record["insiders"][user] = entry
    return record


def evade_cover(frame: pd.DataFrame, config: dict[str, Any], *, cover: int = 20, minutes: int = 30, seed: int = 42) -> pd.DataFrame:
    """Insert `cover` benign events of the same account around every keyed test event; returns the extended frame.

    The cover rows are copies of the account's own benign test-period events, placed on a symmetric
    grid of ±`minutes` around the keyed event (`cover // 2` before it, the rest after).
    """
    if cover <= 0 or minutes <= 0:
        raise ValueError("cover and minutes must be positive")
    keyed = keyed_test_mask(frame, config)
    ts = frame["timestamp"]
    benign = period_mask(ts, config["split"]["test"]) & ~frame["eval_is_malicious_event"].to_numpy(dtype=bool)
    subject = frame["subject_id"].astype(str).to_numpy()
    spacing = minutes / (cover // 2) if cover // 2 else minutes
    offsets = pd.to_timedelta(
        np.r_[np.arange(-cover // 2, 0), np.arange(1, cover - cover // 2 + 1)] * spacing, unit="m"
    )
    rng = np.random.RandomState(seed)
    extra: list[pd.DataFrame] = []
    for row in np.flatnonzero(keyed):
        own = np.flatnonzero(benign & (subject == subject[row]))
        if not len(own):
            continue
        block = frame.iloc[own[rng.randint(0, len(own), size=len(offsets))]].copy()
        block["timestamp"] = ts.iloc[row] + offsets
        block["event_id"] = [f"eg6-cover-{int(row)}-{i}" for i in range(len(offsets))]
        if "event_seq" in block:
            block["event_seq"] = -1
        block["eval_is_malicious_event"] = False
        block["eval_is_insider_window"] = False
        block["eval_scenario_id"] = 0
        if "eval_insider_id" in block:
            block["eval_insider_id"] = ""
        extra.append(block)
    extended = pd.concat([frame, *extra], ignore_index=True) if extra else frame
    extended.attrs["eg6_cover"] = {"mode": "cover", "cover": cover, "minutes": minutes, "inserted_rows": int(sum(len(b) for b in extra))}
    return extended


def apply_condition(frame: pd.DataFrame, config: dict[str, Any], condition: str, *, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    """`clean` | `poison:<ratio>` | `global:<ratio>` | `evade:<slow|cover|slow+cover>` -> (frame, what was done)."""
    kind, _, argument = condition.partition(":")
    stats: dict[str, Any] = {"condition": condition}
    if kind == "clean":
        return _finalize(frame), stats
    if kind == "poison":
        stats.update(poison_seen_insiders(frame, config, float(argument), seed=seed))
    elif kind == "global":
        stats.update(poison_global(frame, config, float(argument), seed=seed))
    elif kind == "evade":
        for operator in argument.split("+"):
            if operator == "slow":
                stats["slow"] = evade_slow(frame, config)
            elif operator == "cover":
                frame = evade_cover(frame, config, seed=seed)
                stats["cover"] = frame.attrs["eg6_cover"]
            else:
                raise ValueError(f"unknown evasion operator {operator!r} (slow, cover)")
    else:
        raise ValueError(f"unknown condition {condition!r} (clean, poison:<ratio>, global:<ratio>, evade:<slow|cover|slow+cover>)")
    return _finalize(frame), stats


def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Chronological order again, then the causal USB state of the manipulated stream."""
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    build_parquet._add_cert_device_alert(frame)
    return frame
