"""M2: Device trust model (CERT USB/exe risk & SPEDIA Wazuh alert level / syscheck)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from zt_engine.models.base import BaseTrustModel, FrameScores, normal_event_mask

TELEMETRY_CONFIDENCE = 0.9
NO_TELEMETRY_CONFIDENCE = 0.6
HIGH_ALERT = 0.8
CRITICAL_ALERT_GATE = 1.0  # Wazuh level 12 (max severity) -> revoke in-flight sessions


class DeviceTrustModel(BaseTrustModel):
    """Evaluates terminal/host integrity independently from M3 behavior prediction.

    This is the only model allowed to read the normalized `device_alert_level` channel
    (CERT: causal USB mount / removable `.exe` write state; SPEDIA: smoothed Wazuh level).
    """

    model_name: str = "m2_device"

    def __init__(self) -> None:
        self.alert_p99_by_role: dict[str, float] = {}
        self.global_alert_p99: float = 0.0

    def fit(self, train_data: pd.DataFrame) -> DeviceTrustModel:
        """Fit baseline device alert distributions on the training split (normal events)."""
        normal = train_data[normal_event_mask(train_data)]
        self.alert_p99_by_role = {
            str(k): float(v)
            for k, v in normal.groupby("subject_role_tier", observed=True)["device_alert_level"].quantile(0.99).items()
        }
        self.global_alert_p99 = float(normal["device_alert_level"].quantile(0.99)) if len(normal) else 0.0
        return self

    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        alert = df["device_alert_level"].fillna(0.0).to_numpy(dtype=np.float64)
        trust = 1.0 - alert
        has_telemetry = alert > 0
        scores = FrameScores(
            trust=trust,
            confidence=np.where(has_telemetry, TELEMETRY_CONFIDENCE, NO_TELEMETRY_CONFIDENCE),
            hard_gate=alert >= CRITICAL_ALERT_GATE,
            reasons=[[] for _ in range(len(df))],
            extras={"device_alert_level": alert},
        )
        scores.add_reason(scores.hard_gate, "m2_hard_gate_critical_device_alert")
        scores.add_reason(has_telemetry & ~scores.hard_gate & (alert >= HIGH_ALERT), "m2_high_device_alert")
        scores.add_reason(has_telemetry & (alert < HIGH_ALERT), "m2_device_alert_raised")
        return scores
