"""M2: Pure device trust model (CERT removable-media habit & causal rate burst; SPEDIA Wazuh level)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask

TELEMETRY_CONFIDENCE = 0.90  # active device anomaly / Wazuh alert evidence
ROUTINE_USB_CONFIDENCE = 0.45  # routine daytime USB on own terminal
NO_TELEMETRY_CONFIDENCE = 0.15  # no device/EDR telemetry on this event (subjective-logic low certainty)
UNKNOWN_USER_CONFIDENCE = 0.60
HIGH_ALERT = 0.8
CRITICAL_ALERT_GATE = 1.0  # Wazuh level 12 (max severity) -> revoke in-flight sessions

ROUTINE_USB_EVENTS = 20  # a user with this many train USB events is a habitual USB user
TRUST_ROUTINE = 0.95
TRUST_OFF_HOURS = 0.35  # removable media mounted outside working hours (catches S1 even for habitual USB users)
TRUST_UNUSUAL_USER = 0.45  # a user who rarely/never used removable media during training starts to
TRUST_FOREIGN_HOST = 0.30  # removable media mounted on a terminal that is not the subject's own
TRUST_EXE_WRITE = 0.15  # an executable written to removable media
# Cold start: a user without train history has no personal baseline, which is not itself evidence.
UNKNOWN_USER_USB_HABIT_7D = 5  # trailing 7-day mounts that establish a habit for an unseen user
TRUST_UNKNOWN_USER_USB = 0.78  # isolated daytime mount on the own terminal by an unseen user
UNKNOWN_USB_ROUTINE_CONF = 0.25  # ... scored with a low (neutral-prior) confidence

# Strictly causal per-user 7-day / 24h USB rate surge parameters (pure peripheral telemetry).
USB_BURST_Z7_START = 1.6  # benign 95th percentile is ~1.54
USB_BURST_Z7_SPAN = 2.4
USB_BURST_RATIO7_START = 0.94  # benign 99th percentile is ~0.97
USB_BURST_RATIO7_SPAN = 0.22
USB_BURST_Z24_START = 2.5
USB_BURST_Z24_SPAN = 2.5
USB_BURST_MIN_MAX7 = 3.0  # require an established multi-mount habit before scoring a surge
USB_BURST_CONF_THRESHOLD = 0.20
EXTREME_USB_RATIO7 = 1.10  # >= 10% above 10-month personal peak
EXTREME_USB_Z7 = 3.0  # AND >= 3.0 sigma above personal mean (val benign rate ~2.6-3.1e-4 << 5e-4)


class DeviceTrustModel(BaseTrustModel):
    """Evaluates terminal/peripheral integrity strictly via device channels (independent of M5).

    This is the only model allowed to read the device alert channel:
    * SPEDIA: `device_alert_level` is the normalized Wazuh level.
    * CERT: pure removable-media telemetry (per-user USB habit baseline, causal 7d/24h mount rate
      surge vs personal baseline, off-hours mount, USB mounted on a non-own terminal, and `.exe`
      written to removable media). A user without train history is scored from trailing evidence
      only: a neutral low-confidence prior for a daytime mount on the own terminal, the full
      penalty for off-hours / foreign-terminal / executable-write evidence. General non-USB
      terminal ownership stays in M5 to prevent redundant modeling. When no device telemetry is
      present, epistemic confidence stays low (`0.15`) so M2 never dilutes M3/M4/M5 during fusion.
    """

    model_name: str = "m2_device"
    STRING_COLUMNS = ("subject_id", "subject_role_tier", "action_canonical")
    BOOL_COLUMNS = ("usb_mounted", "removable_exe_write", "is_off_hours")
    INT_COLUMNS = ("host_class",)
    FLOAT_COLUMNS = ("device_alert_level", "recent_usb_count_24h", "recent_usb_count_7d")
    MISSING = {
        "action_canonical": "",
        "device_alert_level": 0.0,
        "usb_mounted": False,
        "removable_exe_write": False,
        "is_off_hours": False,
        "host_class": 0,
        "recent_usb_count_24h": 0.0,
        "recent_usb_count_7d": 0.0,
    }

    def __init__(self) -> None:
        self.routine_users: set[str] = set()
        self.user_events: dict[str, int] = {}
        self.routine_rate_by_role: dict[str, float] = {}
        self.global_routine_rate: float = 0.0
        # user -> (mean_7d, std_7d, max_7d, mean_24h, std_24h) fitted on train USB events only
        self.user_usb_rate: dict[str, tuple[float, float, float, float, float]] = {}

    def fit(self, train_data: pd.DataFrame) -> DeviceTrustModel:
        """Fit who normally uses removable media and each habitual user's 7d/24h mount rate baseline."""
        normal = train_data[normal_event_mask(train_data)]
        user = normal["subject_id"].astype(str)
        usb = normal["usb_mounted"].fillna(False).to_numpy(dtype=bool) if "usb_mounted" in normal else np.zeros(len(normal), dtype=bool)
        per_user = pd.Series(usb).groupby(user.to_numpy()).agg(["sum", "size"])
        self.user_events = per_user["size"].to_dict()
        self.routine_users = set(per_user.index[per_user["sum"] >= ROUTINE_USB_EVENTS])
        habitual = user.isin(self.routine_users).to_numpy()
        # Descriptive only: since the cold-start fix an unseen user is judged by trailing
        # evidence (`recent_usb_count_7d`), never by how common USB is in the role.
        self.routine_rate_by_role = {
            str(k): float(v)
            for k, v in pd.Series(habitual).groupby(normal["subject_role_tier"].astype(str).to_numpy()).mean().items()
        }
        self.global_routine_rate = float(habitual.mean()) if len(habitual) else 0.0

        self.user_usb_rate = {}
        if usb.any() and "recent_usb_count_7d" in normal.columns:
            usb_rows = normal.loc[usb, ["subject_id", "recent_usb_count_7d", "recent_usb_count_24h"]].copy()
            usb_rows["subject_id"] = usb_rows["subject_id"].astype(str)
            for uid, grp in usb_rows.groupby("subject_id", sort=False):
                if uid not in self.routine_users:
                    continue
                c7 = grp["recent_usb_count_7d"].to_numpy(dtype=np.float64)
                c24 = grp["recent_usb_count_24h"].to_numpy(dtype=np.float64)
                self.user_usb_rate[uid] = (
                    float(c7.mean()),
                    float(max(c7.std(), 1.0)),
                    float(c7.max()),
                    float(c24.mean()),
                    float(max(c24.std(), 1.0)),
                )
        return self

    def _usb_trust(self, c: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Trust for removable-media events, from train-time habit & causal 7d/24h rate baselines."""
        user = c["subject_id"]
        known = np.array([u in self.user_events for u in user])
        # Users without train history (new / held-out) are never charged for the missing baseline
        # itself: an established trailing-7d habit counts as routine, and anything else gets a
        # neutral prior. Only real evidence (off-hours / foreign terminal / executable write)
        # is penalised for them, at the raised `UNKNOWN_USER_CONFIDENCE`.
        habit = ~known & (c["recent_usb_count_7d"] >= UNKNOWN_USER_USB_HABIT_7D)
        routine = np.array([(u in self.routine_users) if k else h for u, k, h in zip(user, known, habit)])
        off_hours, host, exe = c["is_off_hours"], c["host_class"], c["removable_exe_write"]
        # Only count foreign-host USB when host ownership is known and not own (0=unknown, 1=own).
        foreign = (host != 1) & (host != 0)
        base = np.where(routine, TRUST_ROUTINE, np.where(known, TRUST_UNUSUAL_USER, TRUST_UNKNOWN_USER_USB))
        trust = np.where(off_hours, np.minimum(base, TRUST_OFF_HOURS), base)
        trust = np.where(foreign, np.minimum(trust, TRUST_FOREIGN_HOST), trust)
        trust = np.where(exe, TRUST_EXE_WRITE, trust)

        # Causal personal peripheral-rate surge (catches daytime own-host bulk USB exfiltration).
        c7 = c["recent_usb_count_7d"]
        c24 = c["recent_usb_count_24h"]
        burst = np.zeros(len(user), dtype=np.float64)
        extreme_surge = np.zeros(len(user), dtype=bool)
        for i, uid in enumerate(user):
            stats = self.user_usb_rate.get(uid)
            if stats is None:
                continue
            m7, s7, max7, m24, s24 = stats
            if max7 < USB_BURST_MIN_MAX7 or c7[i] <= 0.0:
                continue
            z7 = (c7[i] - m7) / s7
            r7 = c7[i] / max7
            z24 = (c24[i] - m24) / s24
            if r7 >= EXTREME_USB_RATIO7 and z7 >= EXTREME_USB_Z7:
                extreme_surge[i] = True
            b7 = max(0.0, (z7 - USB_BURST_Z7_START) / USB_BURST_Z7_SPAN)
            br = max(0.0, (r7 - USB_BURST_RATIO7_START) / USB_BURST_RATIO7_SPAN)
            b24 = max(0.0, (z24 - USB_BURST_Z24_START) / USB_BURST_Z24_SPAN) * 0.6
            score = max(b7, br, b24)
            if score > 0.0:
                burst[i] = min(score, 1.5)
        burst_hit = burst > 0.0
        if burst_hit.any():
            burst_trust = TRUST_ROUTINE * np.exp(-2.2 * burst)
            trust = np.where(burst_hit, np.minimum(trust, burst_trust), trust)

        unusual = ~routine & known  # "unusual user" needs a train baseline to be unusual against
        anomalous = unusual | off_hours | foreign | exe | (burst >= USB_BURST_CONF_THRESHOLD) | extreme_surge
        conf = np.where(anomalous, np.where(known, TELEMETRY_CONFIDENCE, UNKNOWN_USER_CONFIDENCE), ROUTINE_USB_CONFIDENCE)
        conf = np.where(~known & ~anomalous, np.where(routine, ROUTINE_USB_CONFIDENCE, UNKNOWN_USB_ROUTINE_CONF), conf)
        return trust, conf, [unusual, off_hours, foreign, exe, burst_hit, extreme_surge]

    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        n = len(c["subject_id"])
        alert = c["device_alert_level"]
        reasons: list[list[str]] = [[] for _ in range(n)]

        trust = np.full(n, TRUST_ROUTINE)
        wazuh = alert > 0  # SPEDIA: the normalized Wazuh level is the device signal
        trust[wazuh] = 1.0 - alert[wazuh]
        confidence = np.where(wazuh, TELEMETRY_CONFIDENCE, NO_TELEMETRY_CONFIDENCE)

        # Score both USB mounts (`usb_mounted`) and paired disconnects (`Device_Event` with recent mount),
        # while never touching non-USB SPEDIA Device_Events (where `recent_usb_count_7d == 0`).
        usb_event = (
            c["usb_mounted"]
            | ((c["action_canonical"] == "Device_Event") & (c["recent_usb_count_7d"] > 0))
        ) & ~wazuh
        extreme_usb_surge = np.zeros(n, dtype=bool)
        if usb_event.any():
            rows = np.flatnonzero(usb_event)
            usb_trust, usb_confidence, flags = self._usb_trust({k: v[rows] for k, v in c.items()})
            trust[rows], confidence[rows] = usb_trust, usb_confidence
            extreme_usb_surge[rows] = flags[5]
            names = (
                "m2_unusual_usb_user",
                "m2_usb_off_hours",
                "m2_usb_on_foreign_host",
                "m2_exe_written_to_removable_media",
                "m2_usb_rate_surge_vs_user_baseline",
                "m2_hard_gate_extreme_usb_rate_surge",
            )
            hit = np.zeros(len(rows), dtype=bool)
            for mask, reason in zip(flags, names):
                hit |= mask
                for i in rows[mask]:
                    if reason not in reasons[i]:
                        reasons[i].append(reason)
            for i in rows[~hit]:
                reasons[i].append("m2_routine_usb_use")
        for i in np.flatnonzero(wazuh & (alert >= HIGH_ALERT) & (alert < CRITICAL_ALERT_GATE)):
            reasons[i].append("m2_high_device_alert")
        for i in np.flatnonzero(wazuh & (alert < HIGH_ALERT)):
            reasons[i].append("m2_device_alert_raised")
        hard_gate = alert >= CRITICAL_ALERT_GATE
        for i in np.flatnonzero(hard_gate):
            reasons[i].append("m2_hard_gate_critical_device_alert")
        return FrameScores(
            trust=trust,
            confidence=confidence,
            hard_gate=hard_gate,
            reasons=reasons,
            extras={"device_alert_level": alert, "extreme_usb_surge": extreme_usb_surge},
        )
