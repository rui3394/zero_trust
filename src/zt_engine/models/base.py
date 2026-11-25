"""Shared contract (`ModelScore` and `BaseTrustModel`) across all five T01 trust models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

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


def labeled_benign_mask(df: pd.DataFrame) -> np.ndarray:
    """Evaluation-only: rows that are neither answer-keyed malicious nor inside an insider window.

    Unlike `normal_event_mask` this always reads the labels: it is for validation calibration and
    reporting, never for fitting, and is therefore independent of the purge switch.
    """
    mask = np.ones(len(df), dtype=bool)
    for col in ("eval_is_malicious_event", "eval_is_insider_window"):
        if col in df:
            mask &= ~df[col].to_numpy(dtype=bool)
    return mask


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
    """Abstract base class enforced across all five decoupled trust evaluators.

    A model scores *columns* (`score_columns`): a mapping of column name -> numpy array. The
    batch path (`score_frame`) and the single-request path (`score_row`) both build that mapping
    and share the scoring code, so the two paths cannot drift apart.
    """

    model_name: str = "base"
    STRING_COLUMNS: tuple[str, ...] = ()
    BOOL_COLUMNS: tuple[str, ...] = ()
    INT_COLUMNS: tuple[str, ...] = ()
    FLOAT_COLUMNS: tuple[str, ...] = ()
    MISSING: dict[str, Any] = {}  # value used when a column is absent (optional context)

    @abstractmethod
    def fit(self, train_data: Any) -> BaseTrustModel:
        """Fit baseline parameters strictly on train-split artifacts."""

    @abstractmethod
    def score_columns(self, c: Mapping[str, np.ndarray]) -> FrameScores:
        """Score a mapping of column name -> numpy array (any number of rows)."""

    def _convert(self, name: str, values: Any) -> np.ndarray:
        default = self.MISSING.get(name)
        if name in self.STRING_COLUMNS:
            return np.asarray([str(v) for v in values], dtype=object)
        if name in self.BOOL_COLUMNS:
            return np.asarray(values, dtype=bool)
        array = np.asarray(values, dtype=np.float64)
        if name in self.INT_COLUMNS:
            return np.where(np.isnan(array), int(default or 0), array).astype(np.int64)
        return np.where(np.isnan(array), float(default or 0.0), array)

    def columns_of(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Typed columns of an event frame, with defaults for optional ones."""
        n = len(df)
        out: dict[str, np.ndarray] = {}
        for name in (*self.STRING_COLUMNS, *self.BOOL_COLUMNS, *self.INT_COLUMNS, *self.FLOAT_COLUMNS):
            if name in df.columns:
                series = df[name]
                if name in self.STRING_COLUMNS:
                    out[name] = series.astype(str).to_numpy()
                elif name in self.BOOL_COLUMNS:
                    out[name] = series.fillna(self.MISSING.get(name, False)).to_numpy(dtype=bool)
                else:
                    out[name] = self._convert(name, series.to_numpy(dtype=np.float64))
            else:
                out[name] = self._convert(name, [self.MISSING.get(name)] * n)
        return out

    def row_columns(self, row: Mapping[str, Any] | pd.Series) -> dict[str, np.ndarray]:
        """Typed columns for a single request: one-element arrays, no DataFrame construction."""
        values = row.to_dict() if isinstance(row, pd.Series) else dict(row)
        return {
            name: self._convert(name, [values.get(name, self.MISSING.get(name))])
            for name in (*self.STRING_COLUMNS, *self.BOOL_COLUMNS, *self.INT_COLUMNS, *self.FLOAT_COLUMNS)
        }

    def score_frame(self, df: pd.DataFrame, context: dict[str, Any] | None = None) -> FrameScores:
        """Score a whole event frame vectorized."""
        return self.score_columns(self.columns_of(df))

    def score_row(self, row: Mapping[str, Any] | pd.Series) -> FrameScores:
        """Score a single request from a plain mapping (fast path, same code as the batch)."""
        return self.score_columns(self.row_columns(row))

    def score_event(self, event: dict[str, Any] | pd.DataFrame, context: dict[str, Any] | None = None) -> ModelScore:
        """Score a single canonical event and return `<score, confidence, reasons>`."""
        scores = self.score_frame(event.reset_index(drop=True)) if isinstance(event, pd.DataFrame) else self.score_row(event)
        return ModelScore(
            score=float(scores.trust[0]),
            confidence=float(scores.confidence[0]),
            reasons=list(scores.reasons[0]),
            model_name=self.model_name,
        )
