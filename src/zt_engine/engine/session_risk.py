"""U2: Strictly causal log-hazard decaying session risk accumulator (BTCE-inspired sequential evidence).

Operates in **log-hazard space** `h_t = -log(max(trust_t, TRUST_FLOOR))` rather than bounded
linear risk `[0, 1]`, so accumulated risk *never* saturates at `1.0` and preserves full ranking
resolution inside the strict industrial `FPR <= 0.1% - 1%` tail.

Only excess log-hazard above the validation-calibrated mild baseline (`h_mild`, configured via
`mild_fpr`, 99.7th percentile at `mild_fpr = 0.003` of benign validation log-hazard) is carried
forward within each `(subject_id, host_id)` session
and decays exponentially with half-life `half_life_sec`. Isolated routine events stay untouched
(`prev_decayed == 0`), while chained suspicious actions in the same session (such as an off-hours
USB mount followed by repeated file reads, or repeated peripheral bursts) inherit decayed prior
evidence. A `Logoff` closes the session and resets the accumulator; with `logoff_residual` on, a
logoff that ends a risky off-hours / supervisor-host session still shows part of the residual
hazard on its own line. Both batch (`apply_frame`) and single-request (`step_scalar`) paths run
the exact same scalar recurrence (`< 1e-12` diff).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_LN2 = math.log(2.0)
TRUST_FLOOR = 1e-6  # prevents log(0) while preserving ranking depth well below 1e-4
GATE_EXCESS_HAZARD = 1.5  # causal excess log-hazard left in-session after a hard gate fires
MAX_ACCUM_HAZARD = 6.0
LOGOFF_RESIDUAL_MIN_DECAYED = 1.5  # a logoff keeps residual hazard only after a risky session
LOGOFF_RESIDUAL_SHARE = 0.5  # ... and only this share of the usual carry


@dataclass
class _SessionSlot:
    __slots__ = ("accum", "last_ts")
    accum: float
    last_ts: float


class SessionRiskAccumulator:
    """Per-`(subject_id, host_id)` causal exponential-decay excess log-hazard accumulator."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        half_life_sec: float = 1800.0,
        carry_weight: float = 0.35,
        reset_gap_sec: float = 14400.0,
        mild_fpr: float = 0.05,
        logoff_residual: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.half_life_sec = float(half_life_sec)
        self.carry_weight = float(carry_weight)
        self.reset_gap_sec = float(reset_gap_sec)
        self.mild_fpr = float(mild_fpr)
        self.logoff_residual = bool(logoff_residual)
        self.tau_mild: float = 1.0  # corresponding risk quantile (for reporting)
        self.h_mild: float = 0.0  # -log(1 - tau_mild) calibrated on benign val only
        self.is_fitted: bool = False

    def fit(self, benign_val_ungated_risk: np.ndarray) -> SessionRiskAccumulator:
        """Calibrate `h_mild` strictly on benign validation ungated risks (100% unsupervised)."""
        arr = np.asarray(benign_val_ungated_risk, dtype=np.float64)
        if len(arr):
            trust = np.clip(1.0 - arr, TRUST_FLOOR, 1.0)
            hazard = -np.log(trust)
            self.h_mild = float(np.quantile(hazard, 1.0 - self.mild_fpr))
            self.tau_mild = float(1.0 - math.exp(-self.h_mild))
        else:
            self.h_mild = 0.0
            self.tau_mild = 1.0
        self.is_fitted = True
        return self

    def step_scalar(
        self,
        state: dict[tuple[str, str], _SessionSlot],
        subject_id: str,
        host_id: str,
        ts_sec: float,
        action: str,
        ungated_trust: float,
        hard_gated: bool,
        *,
        learn: bool = True,
        is_off_hours: bool = False,
        is_sup_host: bool = False,
    ) -> float:
        """Return session-adjusted pre-gate trust in `(0, 1]` for one request."""
        if not self.enabled or not self.is_fitted:
            return float(ungated_trust)
        key = (subject_id, host_id)
        slot = state.get(key)
        t_clamped = float(ungated_trust)
        if t_clamped < TRUST_FLOOR:
            t_clamped = TRUST_FLOOR
        elif t_clamped > 1.0:
            t_clamped = 1.0
        h_t = -math.log(t_clamped)

        if slot is None:
            prev_decayed = 0.0
        else:
            dt = ts_sec - slot.last_ts
            if dt < 0.0 or dt > self.reset_gap_sec:
                prev_decayed = 0.0
            else:
                prev_decayed = slot.accum * math.exp(-_LN2 * dt / max(self.half_life_sec, 1.0))

        # Only amplify follow-up events that already show non-trivial activity. A Logoff closes the
        # session, but one that ends a risky off-hours / supervisor-host session keeps part of the
        # residual hazard on its own line (the accumulator is still reset below).
        if action == "Logoff" and not (
            getattr(self, "logoff_residual", False) and prev_decayed >= LOGOFF_RESIDUAL_MIN_DECAYED and (is_off_hours or is_sup_host)
        ):
            h_eff = h_t
        else:
            h_eff = h_t + (LOGOFF_RESIDUAL_SHARE if action == "Logoff" else 1.0) * self.carry_weight * prev_decayed
        eff_trust = math.exp(-h_eff)

        if learn:
            if action == "Logoff":
                next_accum = 0.0
            else:
                excess = max(0.0, h_t - self.h_mild)
                if hard_gated and excess < GATE_EXCESS_HAZARD:
                    excess = GATE_EXCESS_HAZARD
                next_accum = min(MAX_ACCUM_HAZARD, prev_decayed + excess)
            state[key] = _SessionSlot(next_accum, ts_sec)
        return eff_trust

    def apply_frame(
        self,
        df: pd.DataFrame,
        ungated_trust: np.ndarray,
        hard_gated: np.ndarray,
    ) -> np.ndarray:
        """Strictly causal chronological pass over `df` (exact match to `step_scalar`)."""
        ungated = np.asarray(ungated_trust, dtype=np.float64)
        if not self.enabled or not self.is_fitted or len(df) == 0:
            return ungated.copy()
        gated = np.asarray(hard_gated, dtype=bool)
        ts_ns = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        ts_sec = ts_ns * 1e-9
        subjects = df["subject_id"].astype(str).to_numpy()
        hosts = df["host_id"].astype(str).to_numpy()
        actions = df["action_canonical"].astype(str).to_numpy()
        # Optional context of a logoff: missing columns mean "neither off-hours nor a supervisor host".
        off_hours = df["is_off_hours"].to_numpy(dtype=bool) if "is_off_hours" in df else np.zeros(len(df), dtype=bool)
        sup_host = df["is_sup_host"].to_numpy(dtype=bool) if "is_sup_host" in df else np.zeros(len(df), dtype=bool)
        residual = getattr(self, "logoff_residual", False)
        order = np.argsort(ts_ns, kind="stable")

        out = np.empty(len(df), dtype=np.float64)
        h_mild = self.h_mild
        carry = self.carry_weight
        decay_rate = _LN2 / max(self.half_life_sec, 1.0)
        reset_gap = self.reset_gap_sec
        state_accum: dict[tuple[str, str], float] = {}
        state_ts: dict[tuple[str, str], float] = {}

        for idx in order:
            key = (subjects[idx], hosts[idx])
            t = float(ts_sec[idx])
            u = float(ungated[idx])
            if u < TRUST_FLOOR:
                u = TRUST_FLOOR
            elif u > 1.0:
                u = 1.0
            h_t = -math.log(u)

            prev_t = state_ts.get(key)
            if prev_t is None:
                prev_decayed = 0.0
            else:
                dt = t - prev_t
                if dt < 0.0 or dt > reset_gap:
                    prev_decayed = 0.0
                else:
                    prev_decayed = state_accum[key] * math.exp(-decay_rate * dt)

            act = actions[idx]
            if act == "Logoff" and not (
                residual and prev_decayed >= LOGOFF_RESIDUAL_MIN_DECAYED and (off_hours[idx] or sup_host[idx])
            ):
                h_eff = h_t
            else:
                h_eff = h_t + (LOGOFF_RESIDUAL_SHARE if act == "Logoff" else 1.0) * carry * prev_decayed
            out[idx] = math.exp(-h_eff)

            if act == "Logoff":
                state_accum[key] = 0.0
            else:
                excess = h_t - h_mild if h_t > h_mild else 0.0
                if gated[idx] and excess < GATE_EXCESS_HAZARD:
                    excess = GATE_EXCESS_HAZARD
                nxt = prev_decayed + excess
                state_accum[key] = MAX_ACCUM_HAZARD if nxt > MAX_ACCUM_HAZARD else nxt
            state_ts[key] = t
        return out


def timestamp_to_seconds(value: Any) -> float:
    """Convert Timestamp / numpy datetime64 / string to POSIX seconds."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return float(pd.Timestamp(value).value) * 1e-9
