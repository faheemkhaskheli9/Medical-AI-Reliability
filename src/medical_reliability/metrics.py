"""Binary discrimination, calibration and selective prediction metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def validate(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("equal nonempty vectors required")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("binary labels and finite probabilities in [0,1] required")
    return y.astype(int), p


def calibration_bins(y, p, bins=10):
    y, p = validate(y, p)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("positive integer bin count required")
    index = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = index == i
        rows.append({"bin": i, "low": i / bins, "high": (i + 1) / bins,
                     "n": int(mask.sum()),
                     "mean_probability": float(p[mask].mean()) if mask.any() else None,
                     "positive_fraction": float(y[mask].mean()) if mask.any() else None})
    return rows


def binary_metrics(y, p, threshold=.5, bins=10):
    y, p = validate(y, p)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold outside [0,1]")
    pred = p >= threshold
    q = np.clip(p, 1e-12, 1 - 1e-12)
    both = len(np.unique(y)) == 2
    calibration = calibration_bins(y, p, bins)
    ece = sum(row["n"] / len(y) * abs(row["mean_probability"] - row["positive_fraction"])
              for row in calibration if row["n"])
    tp, fp = int(((y == 1) & pred).sum()), int(((y == 0) & pred).sum())
    tn, fn = int(((y == 0) & ~pred).sum()), int(((y == 1) & ~pred).sum())
    return {
        "n": len(y), "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if both else None,
        "auprc": float(average_precision_score(y, p)) if both else None,
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))),
        "ece": float(ece), "ece_bins": bins, "threshold": threshold,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "status": "valid" if both else "single_class_discrimination_undefined",
    }


def selective_metrics(y, p, confidence_threshold, decision_threshold=.5):
    y, p = validate(y, p)
    if not 0 <= decision_threshold <= 1 or not .5 <= confidence_threshold <= 1:
        raise ValueError("invalid thresholds")
    accepted = np.maximum(p, 1 - p) >= confidence_threshold
    errors = (p >= decision_threshold) != y
    return {"coverage": float(accepted.mean()), "accepted_n": int(accepted.sum()),
            "accepted_error": float(errors[accepted].mean()) if accepted.any() else None}


def risk_coverage(y, p, decision_threshold=.5):
    """Tie-aware curve: accept every case at each distinct confidence value."""
    y, p = validate(y, p)
    if not 0 <= decision_threshold <= 1:
        raise ValueError("invalid decision threshold")
    confidence = np.maximum(p, 1 - p)
    errors = (p >= decision_threshold) != y
    order = np.argsort(-confidence, kind="stable")
    conf, err = confidence[order], errors[order]
    ends = np.r_[np.flatnonzero(conf[:-1] != conf[1:]), len(y) - 1]
    return [{"coverage": float((i + 1) / len(y)), "risk": float(err[:i + 1].mean()),
             "threshold": float(conf[i]), "accepted_n": int(i + 1)} for i in ends]

def aurc(curve):
    """Right-step area under the tie-aware risk–coverage curve."""
    if not curve or not np.isclose(curve[-1]["coverage"], 1.):
        raise ValueError("curve must reach full coverage")
    area, previous = 0., 0.
    for row in curve:
        coverage, risk = row["coverage"], row["risk"]
        if not previous < coverage <= 1 or not 0 <= risk <= 1:
            raise ValueError("invalid risk-coverage curve")
        area += (coverage - previous) * risk
        previous = coverage
    return float(area)
