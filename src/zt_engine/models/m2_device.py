"""M2: Device trust model (CERT terminal registration + removable-media baseline, SPEDIA Wazuh level)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask

TELEMETRY_CONFIDENCE = 0.9
NO_TELEMETRY_CONFIDENCE = 0.6
UNKNOWN_USER_CONFIDENCE = 0.6
HIGH_ALERT = 0.8
CRITICAL_ALERT_GATE = 1.0  # Wazuh level 12 (max severity) -> revoke in-flight sessions

ROUTINE_USB_EVENTS = 20  # a user with this many train USB events is a habitual USB user
TRUST_ROUTINE = 0.95
TRUST_OFF_HOURS = 0.60  # removable media mounted outside the working hours
TRUST_UNUSUAL_USER = 0.45  # a user who never used removable media during training starts to
TRUST_FOREIGN_HOST = 0.40  # removable media mounted on a terminal that is not the subject's own
TRUST_EXE_WRITE = 0.20  # an executable written to removable media
TRUST_FOREIGN_TERMINAL = 0.70  # the terminal is somebody else's dedicated machine
TRUST_SHARED_TERMINAL = 0.85  # shared / established terminal that is not the subject's own


class DeviceTrustModel(BaseTrustModel):
    """Evaluates terminal/host integrity independently from M3 behavior prediction.

    This is the only model allowed to read the device alert channel.
    * SPEDIA: `device_alert_level` is the normalized Wazuh level.
    * CERT: a routine removable-media mount is *not* an alert. Trust is judged against a
      per-user usage baseline fitted on the train split (is this a habitual USB user?) and
      against device registration (is the terminal the subject's own?).
    """

    model_name: str = "m2_device"
    STRING_COLUMNS = ("subject_id", "subject_role_tier")
    BOOL_COLUMNS = ("usb_mounted", "removable_exe_write", "is_off_hours")
    INT_COLUMNS = ("host_class",)
    FLOAT_COLUMNS = ("device_alert_level",)
    MISSING = {"device_alert_level": 0.0, "usb_mounted": False, "removable_exe_write": False, "is_off_hours": False, "host_class": 0}

    def __init__(self) -> None:
        self.routine_users: set[str] = set()
        self.user_events: dict[str, int] = {}
        self.routine_rate_by_role: dict[str, float] = {}
        self.global_routine_rate: float = 0.0

    def fit(self, train_data: pd.DataFrame) -> DeviceTrustModel:
        """Fit who normally uses removable media (per user, with a per-role fallback)."""
        normal = train_data[normal_event_mask(train_data)]
        user = normal["subject_id"].astype(str)
        usb = normal["usb_mounted"].fillna(False).to_numpy(dtype=bool) if "usb_mounted" in normal else np.zeros(len(normal), dtype=bool)
        per_user = pd.Series(usb).groupby(user.to_numpy()).agg(["sum", "size"])
        self.user_events = per_user["size"].to_dict()
        self.routine_users = set(per_user.index[per_user["sum"] >= ROUTINE_USB_EVENTS])
        habitual = user.isin(self.routine_users).to_numpy()
        self.routine_rate_by_role = {str(k): float(v) for k, v in pd.Series(habitual).groupby(normal["subject_role_tier"].astype(str).to_numpy()).mean().items()}
        self.global_routine_rate = float(habitual.mean()) if len(habitual) else 0.0
        return self

    def _usb_trust(self, c: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Trust for events with removable media mounted, from the train-time usage baseline."""
        user, role = c["subject_id"], c["subject_role_tier"]
        known = np.array([u in self.user_events for u in user])
        # Users without train history (new / held-out) get their role's habit, never a penalty.
        routine = np.array([
            (u in self.routine_users) if u in self.user_events
            else self.routine_rate_by_role.get(r, self.global_routine_rate) >= 0.5
            for u, r in zip(user, role)
        ])
        off_hours, host, exe = c["is_off_hours"], c["host_class"], c["removable_exe_write"]
        foreign = host != 1
        trust = np.where(routine, TRUST_ROUTINE, TRUST_UNUSUAL_USER)
        trust = np.where(off_hours, np.minimum(trust, TRUST_OFF_HOURS), trust)
        trust = np.where(foreign, np.minimum(trust, TRUST_FOREIGN_HOST), trust)
        trust = np.where(exe, TRUST_EXE_WRITE, trust)
        return trust, np.where(known, TELEMETRY_CONFIDENCE, UNKNOWN_USER_CONFIDENCE), [~routine, off_hours, foreign, exe]

    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        n = len(c["subject_id"])
        alert, host = c["device_alert_level"], c["host_class"]
        reasons: list[list[str]] = [[] for _ in range(n)]

        # Device registration: a terminal that is not the subject's own is less trusted, the most
        # for a dedicated machine that belongs to somebody else.
        trust = np.full(n, TRUST_ROUTINE)
        trust[host == 4] = TRUST_SHARED_TERMINAL
        trust[host == 3] = TRUST_FOREIGN_TERMINAL
        for i in np.flatnonzero(host == 3):
            reasons[i].append("m2_somebody_elses_terminal")
        for i in np.flatnonzero(host == 4):
            reasons[i].append("m2_shared_terminal")

        wazuh = alert > 0  # SPEDIA: the normalized Wazuh level is the device signal
        trust[wazuh] = 1.0 - alert[wazuh]
        confidence = np.where(wazuh, TELEMETRY_CONFIDENCE, NO_TELEMETRY_CONFIDENCE)

        mounted = c["usb_mounted"] & ~wazuh
        if mounted.any():
            rows = np.flatnonzero(mounted)
            usb_trust, usb_confidence, flags = self._usb_trust({k: v[rows] for k, v in c.items()})
            trust[rows], confidence[rows] = usb_trust, usb_confidence
            names = ("m2_unusual_usb_user", "m2_usb_off_hours", "m2_usb_on_foreign_host", "m2_exe_written_to_removable_media")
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
        return FrameScores(trust=trust, confidence=confidence, hard_gate=hard_gate, reasons=reasons, extras={"device_alert_level": alert})
