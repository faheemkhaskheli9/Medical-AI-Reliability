"""Synthetic calibration/shift smoke benchmark; no real medical datasets."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .calibration import TemperatureScaler
from .metrics import aurc, binary_metrics, calibration_bins, risk_coverage, selective_metrics
from .reporting import array_hash, write_csv, write_run
from .shifts import generate, null_shift, prior_shift, verify_disjoint

DEFAULT_CONFIG = {
    "experiment": "synthetic_reliability", "profile": "toy", "seed": 19,
    "train_n": 800, "validation_n": 300, "test_n": 300, "bins": 10,
    "decision_threshold": .5, "target_validation_coverage": .8,
    "covariate_severities": [.5, 1., 2.], "conditional_change": 3.6,
    "prior_prevalence": .8, "logit_scale": 1.8,
}


def run(output: Path, config=None):
    t0 = perf_counter()
    cfg = DEFAULT_CONFIG.copy() if config is None else config
    seed = cfg["seed"]
    if not 0 < cfg["target_validation_coverage"] <= 1:
        raise ValueError("target coverage must be in (0,1]")
    if not np.isfinite(cfg["logit_scale"]) or cfg["logit_scale"] <= 0:
        raise ValueError("logit scale must be positive")
    train = generate(cfg["train_n"], seed, "train")
    val = generate(cfg["validation_n"], seed + 1, "validation")
    test = generate(cfg["test_n"], seed + 2, "clean")
    covariates = [generate(cfg["test_n"], seed + 3 + i, f"covariate_{severity}",
                           covariate=severity)
                  for i, severity in enumerate(cfg["covariate_severities"])]
    prior = prior_shift(cfg["test_n"], seed + 20, cfg["prior_prevalence"])
    conditional = generate(cfg["test_n"], seed + 30, "conditional",
                           conditional=cfg["conditional_change"])
    verify_disjoint(train, val, test, *covariates, prior, conditional)
    null = null_shift(test)
    model = LogisticRegression(random_state=seed).fit(train.x[:, :2], train.y)
    # Deliberately mis-scaled raw logits to exercise calibration; not a clinical model.
    def logits(x):
        return model.decision_function(x[:, :2]) * cfg["logit_scale"]
    if not np.array_equal(logits(test.x), logits(null.x)):
        raise AssertionError("output-null intervention changed frozen logits")
    val_logits = logits(val.x)
    scaler = TemperatureScaler.fit(val_logits, val.y)
    raw_val = expit(val_logits)
    calibrated_val = scaler.predict(val_logits)
    thresholds = {
        key: float(np.quantile(np.maximum(p, 1 - p), 1 - cfg["target_validation_coverage"]))
        for key, p in [("raw", raw_val), ("calibrated", calibrated_val)]
    }
    rows, cases, bins, curves = [], [], [], []
    cohorts = [test, null, *covariates, prior, conditional]
    hashes = {c.shift: array_hash(np.column_stack([c.x, c.y])) for c in [train, val, *cohorts]}
    for c in cohorts:
        z = logits(c.x)
        for method, p in [("raw", expit(z)), ("calibrated", scaler.predict(z))]:
            metrics = binary_metrics(c.y, p, cfg["decision_threshold"], cfg["bins"])
            selective = selective_metrics(c.y, p, thresholds[method], cfg["decision_threshold"])
            coverage_curve = risk_coverage(c.y, p, cfg["decision_threshold"])
            rows.append({"shift": c.shift, "method": method,
                         "confidence_threshold": thresholds[method], **metrics, **selective,
                         "aurc_right_step_tie_aware": aurc(coverage_curve)})
            cases.extend({"shift": c.shift, "method": method, "case": cid, "label": int(y),
                          "probability": float(prob), "logit": float(logit)}
                         for cid, y, prob, logit in zip(c.ids, c.y, p, z))
            bins.extend({"shift": c.shift, "method": method, **b}
                        for b in calibration_bins(c.y, p, cfg["bins"]))
            curves.extend({"shift": c.shift, "method": method, **r}
                          for r in coverage_curve)
    write_run(output, cfg, rows, cases, hashes, perf_counter() - t0, [
        "Synthetic controlled distributions only; independent rather than paired shifted cohorts except output-null.",
        "Raw logits are deliberately over-scaled; observed calibration effects are demonstration only.",
        "No MedMNIST-C, site validation, delayed-label monitoring or medical safety claims.",
        "Single training seed and no confidence intervals; thresholds fixed from validation.",
    ])
    write_csv(output / "calibration_bins.csv", bins)
    write_csv(output / "risk_coverage.csv", curves)
    (output / "calibration.json").write_text(json.dumps({
        "method": "temperature", "temperature": scaler.temperature,
        "validation_confidence_thresholds": thresholds,
        "validation_n": len(val.y), "validation_hash": hashes["validation"],
        "model_coefficients": model.coef_.tolist(), "model_intercept": model.intercept_.tolist(),
        "model_features": [0, 1],
    }, indent=2) + "\n")
    return rows
