"""Deterministic uncertainty adapters: confidence, entropy, MC dropout, and ensembles.

Score orientation convention:
- Uncertainty quantities (``predictive_entropy``, ``expected_entropy``,
  ``mutual_information``, ``member_std``) are higher when the model is MORE uncertain.
- Selection scores returned by ``selection_scores`` are higher when the model is
  MORE certain/confident, matching ``risk_coverage_by_score`` and ``selective_by_score``.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .calibration import TemperatureScaler
from .image_model import TinyCNN


def binary_entropy(probabilities) -> np.ndarray:
    """Binary Shannon entropy in nats, bounded in [0, ln(2)]."""
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0 - 1e-12)
    return -(p * np.log(p) + (1.0 - p) * np.log1p(-p))


def summarize_member_probabilities(member_probs: np.ndarray) -> dict[str, np.ndarray]:
    """Summarize a (K, N) probability matrix into mean prediction and uncertainty decomposition."""
    probs = np.asarray(member_probs, dtype=float)
    if probs.ndim != 2 or not probs.shape[0] or not probs.shape[1]:
        raise ValueError("expected non-empty (K, N) probability matrix")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("member probabilities must be finite in [0, 1]")
    mean_prob = probs.mean(axis=0)
    pred_entropy = binary_entropy(mean_prob)
    exp_entropy = binary_entropy(probs).mean(axis=0)
    mutual_info = np.maximum(pred_entropy - exp_entropy, 0.0)
    member_std = probs.std(axis=0, ddof=0) if probs.shape[0] > 1 else np.zeros_like(mean_prob)
    confidence = np.maximum(mean_prob, 1.0 - mean_prob)
    return {
        "mean_prob": mean_prob,
        "confidence": confidence,
        "predictive_entropy": pred_entropy,
        "expected_entropy": exp_entropy,
        "mutual_information": mutual_info,
        "member_std": member_std,
    }


def selection_scores(summary: dict[str, np.ndarray], *, include_epistemic: bool = True) -> dict[str, np.ndarray]:
    """Return higher-is-more-certain selection scores for selective prediction."""
    scores = {
        "confidence": summary["confidence"],
        "neg_entropy": -summary["predictive_entropy"],
    }
    if include_epistemic:
        scores["neg_mutual_information"] = -summary["mutual_information"]
        scores["neg_member_std"] = -summary["member_std"]
    return scores


@dataclass(frozen=True)
class SingleModelAdapter:
    model: TinyCNN
    scaler: TemperatureScaler | None = None

    def predict_summary(self, images) -> dict[str, np.ndarray]:
        logits = self.model.logits(images)
        p = self.scaler.predict(logits) if self.scaler is not None else expit(logits)
        return summarize_member_probabilities(p[None, :])


@dataclass(frozen=True)
class MCDropoutAdapter:
    """Deterministic test-time feature-map dropout over a trained TinyCNN."""
    model: TinyCNN
    scaler: TemperatureScaler | None = None
    n_passes: int = 16
    dropout_rate: float = 0.2
    seed: int = 101

    def __post_init__(self):
        if self.n_passes < 2 or not 0 < self.dropout_rate < 1:
            raise ValueError("n_passes >= 2 and 0 < dropout_rate < 1 required")

    def predict_members(self, images) -> np.ndarray:
        _, _, features, _, _ = self.model._forward(images)
        rng = np.random.default_rng(self.seed)
        keep = 1.0 - self.dropout_rate
        members = []
        for _ in range(self.n_passes):
            mask = (rng.random(features.shape) < keep).astype(float) / keep
            pooled = (features * mask).mean(axis=(1, 2))
            logits = pooled @ self.model.head + self.model.intercept[0]
            p = self.scaler.predict(logits) if self.scaler is not None else expit(logits)
            members.append(p)
        return np.stack(members, axis=0)

    def predict_summary(self, images) -> dict[str, np.ndarray]:
        return summarize_member_probabilities(self.predict_members(images))


@dataclass(frozen=True)
class TinyCNNEnsemble:
    """Deep ensemble of independently initialized and trained TinyCNN models."""
    members: tuple[TinyCNN, ...]
    seeds: tuple[int, ...]
    scalers: tuple[TemperatureScaler, ...] | None = None

    @classmethod
    def fit(cls, train_images, train_labels, *, seeds=(41, 42, 43, 44, 45), epochs=12):
        seeds = tuple(seeds)
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            raise ValueError("ensemble requires at least two distinct seeds")
        models = tuple(
            TinyCNN.initialize(s).fit(train_images, train_labels, seed=s, epochs=epochs)
            for s in seeds
        )
        return cls(members=models, seeds=seeds, scalers=None)

    def calibrate(self, val_images, val_labels) -> "TinyCNNEnsemble":
        """Fit validation-only temperature scaling independently per ensemble member."""
        scalers = tuple(
            TemperatureScaler.fit(m.logits(val_images), val_labels) for m in self.members
        )
        return TinyCNNEnsemble(members=self.members, seeds=self.seeds, scalers=scalers)

    def predict_members(self, images) -> np.ndarray:
        out = []
        for i, model in enumerate(self.members):
            logits = model.logits(images)
            if self.scalers is not None:
                p = self.scalers[i].predict(logits)
            else:
                p = expit(logits)
            out.append(p)
        return np.stack(out, axis=0)

    def predict_summary(self, images) -> dict[str, np.ndarray]:
        return summarize_member_probabilities(self.predict_members(images))
