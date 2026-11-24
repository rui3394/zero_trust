"""Hard-gate + confidence-weighted trust fusion preventing high-score masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from zt_engine.models.base import FrameScores, ModelScore

# Relative weight of each decoupled dimension; confidence `C_m` scales each contribution.
DEFAULT_WEIGHTS: dict[str, float] = {
    "m1_identity": 0.6,
    "m2_device": 1.0,
    "m3_behavior": 1.2,
    "m4_permission": 1.0,
    "m5_context": 0.9,
}
MODEL_ORDER: tuple[str, ...] = ("m1_identity", "m2_device", "m3_behavior", "m4_permission", "m5_context")


@dataclass(frozen=True)
class FusedTrustResult:
    """Aggregated trust decision input passed to the SA-ZT policy engine."""

    trust_score: float
    uncertainty: float
    hard_gated: bool
    gate_reason: str | None = None
    model_trust: dict[str, float] = field(default_factory=dict)

    @property
    def risk_score(self) -> float:
        return 1.0 - self.trust_score


def _fuse(trust: np.ndarray, confidence: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wc = weights[None, :] * confidence
    denom = wc.sum(axis=1)
    fused = np.where(denom > 0, (wc * trust).sum(axis=1) / np.maximum(denom, 1e-12), 0.5)
    return np.clip(fused, 0.0, 1.0), np.clip(1.0 - denom / weights.sum(), 0.0, 1.0)


def fuse_model_scores(
    scores: Mapping[str, ModelScore],
    *,
    hard_gate_flags: Mapping[str, bool] | None = None,
    weights: Mapping[str, float] | None = None,
) -> FusedTrustResult:
    """Fuse `<S_m, C_m>` outputs with non-compensatory hard gates."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    names = [m for m in MODEL_ORDER if m in scores]
    if not names:
        raise ValueError("no model scores to fuse")
    gate_flags = hard_gate_flags or {}
    gated = [m for m in names if gate_flags.get(m, False)]
    if gated:
        return FusedTrustResult(0.0, 0.0, True, f"hard_gate:{','.join(gated)}", {m: 0.0 for m in names})
    trust, uncertainty = _fuse(
        np.array([[scores[m].score for m in names]]),
        np.array([[scores[m].confidence for m in names]]),
        np.array([w[m] for m in names]),
    )
    return FusedTrustResult(
        float(trust[0]), float(uncertainty[0]), False, None, {m: float(scores[m].score) for m in names}
    )


def fuse_frame_scores(
    frame_scores: Mapping[str, FrameScores],
    *,
    gate_mask: np.ndarray | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Vectorized fusion over an event frame. `gate_mask` zeroes trust (never compensated)."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    names = [m for m in MODEL_ORDER if m in frame_scores]
    trust = np.column_stack([frame_scores[m].trust for m in names])
    confidence = np.column_stack([frame_scores[m].confidence for m in names])
    fused, uncertainty = _fuse(trust, confidence, np.array([w[m] for m in names]))
    gated = np.zeros(len(fused), dtype=bool) if gate_mask is None else np.asarray(gate_mask, dtype=bool)
    return {"trust_fused": np.where(gated, 0.0, fused), "uncertainty": np.where(gated, 0.0, uncertainty), "hard_gated": gated}
