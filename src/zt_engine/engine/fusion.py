"""Confidence-weighted trust fusion with non-compensatory hard gates.

Two fusion laws live here:

* the plain confidence-weighted arithmetic mean (`fuse_frame_scores`), kept as the reference
  because it is what the first MVP used and what the ablations compare against;
* `TailRiskFusion`, fitted on the validation split only. Each model's risk is first mapped onto
  the tail of its own *benign validation* distribution, so no model dominates through scale,
  and the tails are then combined so that one confident extreme model cannot be averaged away
  by four uninformative high scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from zt_engine.models.base import FrameScores, ModelScore

DEFAULT_WEIGHTS: dict[str, float] = {
    "m1_identity": 0.6,
    "m2_device": 1.0,
    "m3_behavior": 1.2,
    "m4_permission": 1.0,
    "m5_context": 0.9,
}
MODEL_ORDER: tuple[str, ...] = ("m1_identity", "m2_device", "m3_behavior", "m4_permission", "m5_context")
FUSION_MODES: tuple[str, ...] = ("mean", "product", "noisy_or", "mean_tail", "logistic")
PROBABILITY_FLOOR = 1e-4
TIE_BREAK = 1e-3  # infinitesimal share of the plain mean, only to order exact ties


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


def _mean_fuse(trust: np.ndarray, confidence: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wc = weights[None, :] * confidence
    denom = wc.sum(axis=1)
    fused = np.where(denom > 0, (wc * trust).sum(axis=1) / np.maximum(denom, 1e-12), 0.5)
    return np.clip(fused, 0.0, 1.0), np.clip(1.0 - denom / weights.sum(), 0.0, 1.0)


def fuse_model_scores(
    scores: Mapping[str, ModelScore],
    *,
    hard_gate_flags: Mapping[str, bool] | None = None,
    weights: Mapping[str, float] | None = None,
    fusion: TailRiskFusion | None = None,
) -> FusedTrustResult:
    """Fuse `<S_m, C_m>` outputs with non-compensatory hard gates (single request)."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    names = [m for m in MODEL_ORDER if m in scores]
    if not names:
        raise ValueError("no model scores to fuse")
    gate_flags = hard_gate_flags or {}
    gated = [m for m in names if gate_flags.get(m, False)]
    if gated:
        return FusedTrustResult(0.0, 0.0, True, f"hard_gate:{','.join(gated)}", {m: 0.0 for m in names})
    trust = np.array([[scores[m].score for m in names]])
    confidence = np.array([[scores[m].confidence for m in names]])
    if fusion is not None:
        fused = float(fusion.fuse(trust, confidence)[0])
    else:
        fused, _ = _mean_fuse(trust, confidence, np.array([w[m] for m in names]))
        fused = float(fused[0])
    return FusedTrustResult(float(fused), 0.0, False, None, {m: float(scores[m].score) for m in names})


def fuse_frame_scores(
    frame_scores: Mapping[str, FrameScores],
    *,
    gate_mask: np.ndarray | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Vectorized arithmetic-mean fusion over an event frame (the reference law)."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    names = [m for m in MODEL_ORDER if m in frame_scores]
    trust = np.column_stack([frame_scores[m].trust for m in names])
    confidence = np.column_stack([frame_scores[m].confidence for m in names])
    fused, uncertainty = _mean_fuse(trust, confidence, np.array([w[m] for m in names]))
    gated = np.zeros(len(fused), dtype=bool) if gate_mask is None else np.asarray(gate_mask, dtype=bool)
    return {"trust_fused": np.where(gated, 0.0, fused), "uncertainty": np.where(gated, 0.0, uncertainty), "hard_gated": gated}


class TailRiskFusion:
    """Validation-calibrated tail fusion (scheme A: product of tail risks, scheme B: non-negative log-odds).

    1. `p_m` = share of *benign validation* events whose model-`m` risk is at least as large as
       the current one (a survival function, so `p_m = 0.01` means "top 1% of benign traffic").
    2. `u_m = clip(1 - p_m / tail_mass, 0, 1) * C_m`: nothing below the tail counts, which is
       what stops four routine `0.95` scores from diluting one extreme model.
    3. scheme A: `S = prod_m (1 - w_m u_m)`; scheme B: logistic on `z_m = -log(p_m) * C_m`
       with weights clipped to be non-negative (at most one weight per model).
    4. scheme A variants: `product` (the formula above), `noisy_or` (geometric mean of the tail probabilities, i.e. the product in log space) and
       `mean_tail`. The arithmetic `mean` (the first MVP's law) is a candidate as well, so the
       incumbent is only replaced by a law that beats it on the validation split.
    All laws are fitted on the validation split; `fit` keeps whichever ranks malicious validation
    events best at FPR = 1% and records the comparison. A `1e-3` share of the plain mean breaks
    exact ties, so the calibrated thresholds stay meaningful for step-shaped laws.
    """

    def __init__(
        self,
        *,
        names: tuple[str, ...] = MODEL_ORDER,
        tail_mass: float = 0.01,
        salience_beta: float = 0.5,
        weights: Mapping[str, float] | None = None,
        modes: tuple[str, ...] = FUSION_MODES,
        fixed_mode: str | None = None,
        seed: int = 42,
    ) -> None:
        self.names = tuple(names)
        self.tail_mass = float(tail_mass)
        self.salience_beta = float(salience_beta)
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.modes = tuple(modes)
        self.fixed_mode = fixed_mode
        self.seed = seed
        self.mode: str | None = None
        self.comparison: dict[str, dict[str, float]] = {}
        self._sorted: list[np.ndarray] = []
        self._logistic: tuple[np.ndarray, float] | None = None
        self._fit_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def is_fitted(self) -> bool:
        return self.mode is not None

    # ------------------------------------------------------------------ fitting
    def fit(self, trust: np.ndarray, confidence: np.ndarray, benign: np.ndarray, labels: np.ndarray) -> TailRiskFusion:
        """Fit on the validation split. `benign` builds the tails, `labels` only choose the law."""
        trust = np.asarray(trust, dtype=np.float64)
        confidence = np.asarray(confidence, dtype=np.float64)
        benign = np.asarray(benign, dtype=bool)
        labels = np.asarray(labels, dtype=bool)
        if trust.shape != confidence.shape or trust.shape[1] != len(self.names):
            raise ValueError("trust/confidence must be (n, len(names))")
        if not benign.any():
            raise ValueError("no benign validation rows: the tails cannot be calibrated")
        self._fit_data = (trust, confidence, benign, labels)
        self._sorted = [np.sort(1.0 - trust[benign, m]) for m in range(trust.shape[1])]
        self._logistic = None
        if labels.any() and (~labels).any():
            self._logistic = self._fit_logistic(trust, confidence, labels)
        best_mode, best = None, -1.0
        for mode in self.modes if self._logistic is not None else tuple(m for m in self.modes if m != "logistic"):
            metrics = self._validate(trust, confidence, labels, mode)
            self.comparison[mode] = metrics
            score = metrics.get("recall_at_fpr_0.01", 0.0)
            # strict improvement only; ties keep the earlier (simpler) law, the mean being first
            if score > best + 1e-9:
                best_mode, best = mode, score
        self.mode = self.fixed_mode if self.fixed_mode is not None else (best_mode or self.modes[0])
        return self

    def _fit_logistic(self, trust: np.ndarray, confidence: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
        from sklearn.linear_model import LogisticRegression

        p = self.tail_probability(trust)
        z = -np.log(np.maximum(p, 1.0 / max(p.shape[0], 2))) * confidence
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
        model.fit(z, labels.astype(int))
        weights = np.clip(model.coef_[0], 0.0, None)  # non-negative: no model may *raise* trust
        total = weights.sum()
        weights = weights / total if total > 0 else np.full(len(self.names), 1.0 / len(self.names))
        return weights, float(np.mean(z[labels] @ weights) - np.quantile(z[~labels] @ weights, 0.99))

    def _validate(self, trust: np.ndarray, confidence: np.ndarray, labels: np.ndarray, mode: str) -> dict[str, float]:
        from zt_engine.eval.metrics import compute_low_fpr_metrics

        risk = 1.0 - self._combine(trust, confidence, mode)
        metrics = compute_low_fpr_metrics(labels, risk)
        return {k: float(v) for k, v in metrics.items() if k.startswith("recall_at_fpr")}

    def without(self, *drop: str) -> TailRiskFusion:
        """The same law restricted to the remaining models, refitted on the same validation rows."""
        if self._fit_data is None:
            raise RuntimeError("not fitted")
        keep = [i for i, name in enumerate(self.names) if name not in drop]
        trust, confidence, benign, labels = self._fit_data
        return TailRiskFusion(
            names=tuple(self.names[i] for i in keep),
            tail_mass=self.tail_mass,
            salience_beta=self.salience_beta,
            weights=self.weights,
            modes=(self.mode,),
            fixed_mode=self.mode,
            seed=self.seed,
        ).fit(trust[:, keep], confidence[:, keep], benign, labels)

    # ------------------------------------------------------------------ transform
    def tail_probability(self, trust: np.ndarray) -> np.ndarray:
        """`p_m`: share of benign validation events with a model-`m` risk >= this one."""
        risk = 1.0 - np.asarray(trust, dtype=np.float64)
        out = np.empty_like(risk)
        for m, sorted_risk in enumerate(self._sorted):
            # Continuous (piecewise-linear) survival function: the rank of `risk` among the benign
            # validation risks, interpolated between neighbours, in (0, 1]. A step ECDF would make
            # two nearly identical scores fall on opposite sides of a step.
            n = len(sorted_risk)
            rank = np.interp(risk[:, m], sorted_risk, np.arange(n, dtype=np.float64))
            out[:, m] = 1.0 - rank / n
        return out

    def tail_risk(self, trust: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        p = self.tail_probability(trust)
        return np.clip(1.0 - p / self.tail_mass, 0.0, 1.0) * np.asarray(confidence, dtype=np.float64)

    def _combine(self, trust: np.ndarray, confidence: np.ndarray, mode: str) -> np.ndarray:
        if mode == "mean":  # the incumbent: confidence-weighted arithmetic mean
            w = np.array([self.weights[name] for name in self.names], dtype=np.float64)
            return _mean_fuse(trust, confidence, w)[0]
        p = self.tail_probability(trust)
        tie = TIE_BREAK * (1.0 - trust.mean(axis=1))
        if mode == "noisy_or":
            # Confidence-weighted geometric mean of benign survival probabilities (log-space
            # Noisy-OR) with symmetric unsupervised extreme-tail salience (`salience_beta`):
            # strictly unsupervised (benign val CDFs only), honours Subjective Logic epistemic
            # confidence `C_m`, and gently prevents a single channel deep in the `< tail_mass`
            # extreme tail from being averaged away by four routine channels.
            w = np.array([self.weights[name] for name in self.names], dtype=np.float64)
            beta = float(getattr(self, "salience_beta", 0.0))
            salience = (1.0 + beta * np.clip(1.0 - p / self.tail_mass, 0.0, 1.0)) if beta > 0.0 else 1.0
            wc = w[None, :] * np.asarray(confidence, dtype=np.float64) * salience
            denom = np.maximum(wc.sum(axis=1), 1e-12)
            return np.exp((wc * np.log(np.clip(p, PROBABILITY_FLOOR, 1.0))).sum(axis=1) / denom) - tie
        if mode == "mean_tail":
            return np.clip(1.0 - self.tail_risk(trust, confidence).mean(axis=1) - tie, 0.0, 1.0)
        if mode == "product":
            w = np.array([self.weights[name] for name in self.names], dtype=np.float64)
            w = w / w.sum()
            return np.clip(np.prod(1.0 - w[None, :] * self.tail_risk(trust, confidence), axis=1) - tie, 0.0, 1.0)
        if self._logistic is None:
            raise RuntimeError("logistic fusion needs both classes on the validation split")
        p = self.tail_probability(trust)
        z = -np.log(np.maximum(p, 1.0 / max(p.shape[0], 2))) * np.asarray(confidence, dtype=np.float64)
        weights, bias = self._logistic
        # Trust falls smoothly once the weighted evidence passes the benign 99% point.
        return np.clip(1.0 / (1.0 + np.exp(np.clip(z @ weights - bias, -30.0, 30.0))) - tie, 0.0, 1.0)

    def fuse(self, trust: np.ndarray, confidence: np.ndarray, *, mode: str | None = None) -> np.ndarray:
        """Fused trust in [0, 1]; callers still apply hard gates on top."""
        if not self.is_fitted:
            raise RuntimeError("TailRiskFusion.fit() first")
        return np.clip(self._combine(trust, confidence, mode or self.mode), 0.0, 1.0)
