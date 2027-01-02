"""REL-014 (R06): OOD detection baselines vs. individual error detection & calibration under shift.

Score orientation convention (explicitly recorded in every output row):
- Positive class for OOD detection is ``is_ood = 1`` (shifted/OOD sample), negative is ``0`` (clean ID).
- Positive class for error detection is ``is_error = 1`` (misclassified sample), negative is ``0`` (correct).
- Every detector score is oriented so HIGHER score means MORE OOD / MORE uncertain.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from .calibration import IsotonicCalibrator, PlattScaler, TemperatureScaler
from .image_data import load_binary_npz, toy_splits
from .image_experiment import corrupt
from .image_model import TinyCNN
from .metrics import binary_metrics
from .reporting import array_hash, write_csv, write_run
from .uncertainty import binary_entropy


def symmetric_binary_energy(logits) -> np.ndarray:
    """Symmetric binary free energy: -log(exp(z/2) + exp(-z/2)), higher near z=0 (more OOD)."""
    z = np.asarray(logits, dtype=float)
    return -np.logaddexp(0.5 * z, -0.5 * z)


@dataclass(frozen=True)
class MahalanobisDetector:
    """Class-conditional Mahalanobis distance on penultimate CNN features (fit on train only)."""
    class_means: tuple[np.ndarray, np.ndarray]
    precision: np.ndarray

    @classmethod
    def fit(cls, train_features, train_labels, *, reg: float = 1e-3) -> "MahalanobisDetector":
        h = np.asarray(train_features, dtype=float)
        y = np.asarray(train_labels, dtype=int)
        if h.ndim != 2 or len(h) != len(y) or len(np.unique(y)) != 2:
            raise ValueError("2-D features with both binary classes required")
        means = [h[y == c].mean(axis=0) for c in (0, 1)]
        centered = np.vstack([h[y == 0] - means[0], h[y == 1] - means[1]])
        cov = (centered.T @ centered) / max(1, len(h) - 2)
        cov_reg = cov + reg * np.eye(h.shape[1])
        precision = np.linalg.inv(cov_reg)
        return cls((means[0], means[1]), precision)

    def score(self, features) -> np.ndarray:
        """Minimum Mahalanobis distance to either ID class centroid (higher = more OOD)."""
        h = np.asarray(features, dtype=float)
        dists = []
        for mu in self.class_means:
            diff = h - mu[None, :]
            d2 = np.einsum("ni,ij,nj->n", diff, self.precision, diff)
            dists.append(np.sqrt(np.maximum(d2, 0.0)))
        return np.minimum(dists[0], dists[1])


def detection_metrics(y_positive, scores, *, target_tpr: float = 0.95) -> dict:
    """Binary detection AUROC, AUPRC, and exact FPR at >= target_tpr (higher score = positive)."""
    y = np.asarray(y_positive, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError("matching finite 1-D vectors required")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "n_neg": n_neg,
            "n_pos": n_pos,
            "auroc": None,
            "auprc": None,
            "fpr_at_95_tpr": None,
            "threshold_at_95_tpr": None,
            "status": "single_class_undefined",
        }
    auroc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    # Evaluate exact tie-aware thresholds over all distinct score values
    thresholds = np.sort(np.unique(s))[::-1]
    best_fpr, best_thr = 1.0, float(thresholds[-1])
    for thr in thresholds:
        pred = s >= thr
        tpr = float((pred & (y == 1)).sum() / n_pos)
        if tpr >= target_tpr - 1e-12:
            fpr = float((pred & (y == 0)).sum() / n_neg)
            best_fpr, best_thr = fpr, float(thr)
            break
    return {
        "n_neg": n_neg,
        "n_pos": n_pos,
        "auroc": auroc,
        "auprc": auprc,
        "fpr_at_95_tpr": best_fpr,
        "threshold_at_95_tpr": best_thr,
        "status": "valid",
    }


def _all_detector_scores(model: TinyCNN, scaler: TemperatureScaler, mahal: MahalanobisDetector, images) -> dict[str, np.ndarray]:
    logits = model.logits(images)
    probs = scaler.predict(logits)
    feats = model.pooled_features(images)
    return {
        "neg_confidence": 1.0 - np.maximum(probs, 1.0 - probs),
        "predictive_entropy": binary_entropy(probs),
        "neg_energy": symmetric_binary_energy(logits),
        "mahalanobis": mahal.score(feats),
    }


def run_ood(output, path=None, sha256=None, terms_confirmed=False, *, seed: int = 41, data_seed: int | None = None):
    """Run R06 OOD vs. error detection benchmark and multi-calibrator shift comparison."""
    t0 = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if path:
        splits, digest = load_binary_npz(path, sha256 or "", terms_confirmed=terms_confirmed)
    else:
        splits, digest = toy_splits(data_seed), None
    train, val, test = splits["train"], splits["val"], splits["test"]

    model = TinyCNN.initialize(seed).fit(train.images, train.labels, seed=seed)
    val_logits = model.logits(val.images)
    temp_scaler = TemperatureScaler.fit(val_logits, val.labels)
    platt_scaler = PlattScaler.fit(val_logits, val.labels)
    iso_cal = IsotonicCalibrator.fit(val_logits, val.labels)
    mahal = MahalanobisDetector.fit(model.pooled_features(train.images), train.labels)

    calibrators = {
        "raw": expit,
        "temperature": temp_scaler.predict,
        "platt": platt_scaler.predict,
        "isotonic": iso_cal.predict,
    }

    rng = np.random.default_rng(data_seed + 77)
    far_uniform = rng.uniform(0.0, 1.0, size=test.images.shape).astype(np.float32)
    far_inverted = np.clip(1.0 - test.images, 0.0, 1.0).astype(np.float32)

    shifted_sets = [
        ("noise_3", corrupt(test.images, "noise", 3, data_seed + 8), test.labels),
        ("blur_3", corrupt(test.images, "blur", 3, data_seed + 8), test.labels),
        ("contrast_1", corrupt(test.images, "contrast", 1, data_seed + 8), test.labels),
        ("contrast_3", corrupt(test.images, "contrast", 3, data_seed + 8), test.labels),
        ("far_ood_inverted", far_inverted, None),
        ("far_ood_uniform", far_uniform, None),
    ]

    id_scores = _all_detector_scores(model, temp_scaler, mahal, test.images)
    id_logits = model.logits(test.images)
    id_preds = (temp_scaler.predict(id_logits) >= 0.5).astype(int)
    id_errors = (id_preds != test.labels).astype(int)

    # 1) Calibration comparison on clean + labeled shifts
    cal_rows = []
    for cond_name, x_cond, y_cond in [("clean", test.images, test.labels)] + [
        (n, x, y) for n, x, y in shifted_sets if y is not None
    ]:
        z = model.logits(x_cond)
        for cal_name, fn in calibrators.items():
            p = fn(z)
            cal_rows.append({"condition": cond_name, "calibrator": cal_name, **binary_metrics(y_cond, p)})

    # 2) OOD detection vs. individual error detection
    rows, cases = [], []
    hashes = {role + "-images": array_hash(s.images) for role, s in splits.items()}
    hashes.update({role + "-labels": array_hash(s.labels) for role, s in splits.items()})

    for ood_name, x_ood, y_ood in shifted_sets:
        hashes[ood_name] = array_hash(x_ood)
        ood_scores = _all_detector_scores(model, temp_scaler, mahal, x_ood)
        y_is_ood = np.concatenate([np.zeros(len(test.images), dtype=int), np.ones(len(x_ood), dtype=int)])

        if y_ood is not None:
            ood_preds = (temp_scaler.predict(model.logits(x_ood)) >= 0.5).astype(int)
            ood_errors = (ood_preds != y_ood).astype(int)
            y_is_error = np.concatenate([id_errors, ood_errors])
        else:
            y_is_error = None

        for det_name in ("neg_confidence", "predictive_entropy", "neg_energy", "mahalanobis"):
            combined = np.concatenate([id_scores[det_name], ood_scores[det_name]])
            ood_m = detection_metrics(y_is_ood, combined)
            rows.append({
                "ood_condition": ood_name,
                "detector": det_name,
                "task": "ood_detection",
                "positive_definition": "is_ood=1 (shifted/OOD vs clean ID)",
                "score_orientation": "higher_means_positive",
                **ood_m,
            })
            if y_is_error is not None:
                err_m = detection_metrics(y_is_error, combined)
                rows.append({
                    "ood_condition": ood_name,
                    "detector": det_name,
                    "task": "error_detection",
                    "positive_definition": "is_error=1 (misclassified in ID+shifted pool)",
                    "score_orientation": "higher_means_positive",
                    **err_m,
                })
            for i, score_val in enumerate(ood_scores[det_name]):
                cases.append({
                    "ood_condition": ood_name,
                    "detector": det_name,
                    "case": f"{ood_name}-{i:04d}",
                    "is_ood": 1,
                    "score": float(score_val),
                })

    config = {
        "experiment": "r06_ood_vs_error_detection",
        "data_sha256": digest,
        "seed": seed,
        "data_seed": data_seed,
        "model_contract": "tiny-cnn-v1",
        "calibrators": list(calibrators),
        "detectors": ["neg_confidence", "predictive_entropy", "neg_energy", "mahalanobis"],
        "target_tpr": 0.95,
        "grouping": "synthetic" if not path else "unknown",
    }
    limitations = [
        "OOD detection (ID vs shifted/OOD) and individual error detection are evaluated and reported separately.",
        "Tiny NumPy CNN with 6 pooled features; Mahalanobis covariance is low-dimensional.",
        "Synthetic corruptions and far-OOD controls, not external hospital site shifts (WILDS Camelyon17 remains REL-010).",
        "No patient grouping or clinical validation.",
    ]
    write_run(
        output, config, rows, cases, hashes, perf_counter() - t0, limitations,
        synthetic=not bool(path),
    )
    write_csv(output / "calibration_comparison.csv", cal_rows)
    return rows
