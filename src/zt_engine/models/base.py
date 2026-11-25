"""Shared contract (`ModelScore` and `BaseTrustModel`) across all five T01 trust models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ModelScore:
    """Standardized output for each independent T01 evaluation model.

    Attributes:
        score: Trust score in `[0.0, 1.0]` (higher = more trusted; `0.0` = untrusted/veto;
            anomaly/risk score is `1.0 - score`).
        confidence: Epistemic confidence `C_m` in `[0.0, 1.0]` based on evidence completeness.
        reasons: Human-readable audit explanations for explainability and PEP logs.
        model_name: Identifier of the decoupled model (e.g., `"m3_behavior"`).
    """

    score: float
    confidence: float
    reasons: list[str] = field(default_factory=list)
    model_name: str = ""


@dataclass
class FrameScores:
    """Vectorized `<score, confidence, reasons>` for a whole event frame (one entry per row)."""

    trust: np.ndarray
    confidence: np.ndarray
    hard_gate: np.ndarray
    reasons: list[list[str]]
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.trust)
        self.trust = np.clip(np.asarray(self.trust, dtype=np.float64), 0.0, 1.0)
        self.confidence = np.clip(np.asarray(self.confidence, dtype=np.float64), 0.0, 1.0)
        if self.hard_gate is None or len(self.hard_gate) != n:
            self.hard_gate = np.zeros(n, dtype=bool)
        self.hard_gate = np.asarray(self.hard_gate, dtype=bool)
        if self.reasons is None or len(self.reasons) != n:
            self.reasons = [[] for _ in range(n)]

    def add_reason(self, mask: np.ndarray, reason: str) -> None:
        for i in np.flatnonzero(np.asarray(mask)):
            self.reasons[i].append(reason)


# `training.purge_train_malicious` (True = Clean-Baseline semi-supervised fitting, False = fully
# unsupervised: the 2010 answer keys are never opened). Set once per pipeline via its config.
PURGE_TRAIN_MALICIOUS: bool = True


def set_purge_train_malicious(enabled: bool) -> bool:
    """Single explicit switch shared by every train-time fitter (splits and models)."""
    global PURGE_TRAIN_MALICIOUS
    PURGE_TRAIN_MALICIOUS = bool(enabled)
    return PURGE_TRAIN_MALICIOUS


def normal_event_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows usable for baseline fitting.

    With `PURGE_TRAIN_MALICIOUS` (default) answer-keyed malicious events and insider windows are
    dropped; otherwise every row is kept and no label column is read at all.
    """
    if not PURGE_TRAIN_MALICIOUS:
        return np.ones(len(df), dtype=bool)
    mask = np.ones(len(df), dtype=bool)
    for col in ("eval_is_malicious_event", "eval_is_insider_window"):
        if col in df:
            mask &= ~df[col].to_numpy(dtype=bool)
    return mask


class BaseTrustModel(ABC):
    """Abstract base class enforced across all five decoupled trust evaluators."""

    model_name: str = "base"

    @abstractmethod
    def fit(self, train_data: Any) -> BaseTrustModel:
        """Fit baseline parameters strictly on train-split artifacts."""

    @abstractmethod
    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        """Score a whole event frame vectorized."""

    def score_event(self, event: dict[str, Any] | pd.DataFrame, context: dict[str, Any] | None = None) -> ModelScore:
        """Score a single canonical event and return `<score, confidence, reasons>`."""
        row = event if isinstance(event, pd.DataFrame) else pd.DataFrame([event])
        scores = self.score_frame(row.reset_index(drop=True), context)
        return ModelScore(
            score=float(scores.trust[0]),
            confidence=float(scores.confidence[0]),
            reasons=list(scores.reasons[0]),
            model_name=self.model_name,
        )
