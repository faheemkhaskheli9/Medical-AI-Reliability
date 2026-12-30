"""Paired image-corruption evaluation and validation-only calibration."""
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter

from .calibration import TemperatureScaler
from .image_data import load_binary_npz, toy_splits
from .image_model import TinyCNN
from .metrics import aurc, binary_metrics, calibration_bins, risk_coverage, selective_metrics
from .reporting import array_hash, stable_hash, write_csv, write_run


def corrupt(images, kind, severity, seed):
    if severity not in (1, 2, 3):
        raise ValueError("severity must be 1, 2 or 3")
    if kind == "noise":
        x = images + np.random.default_rng(seed).normal(0., [.03, .09, .18][severity - 1], images.shape)
    elif kind == "blur":
        x = gaussian_filter(images, sigma=(0., [.5, 1., 1.8][severity - 1], [.5, 1., 1.8][severity - 1]))
    elif kind == "contrast":
        factor = [.8, .55, .3][severity - 1]
        x = .5 + factor * (images - .5)
    else:
        raise ValueError("unknown corruption")
    return np.clip(x, 0, 1).astype(np.float32)


def paired_brier_delta(y, clean, shifted, seed=41, repeats=250):
    """Paired image-level bootstrap, not a patient-level confidence interval."""
    d = (shifted - y)**2 - (clean - y)**2
    rng = np.random.default_rng(seed)
    draws = [float(d[rng.integers(0, len(d), len(d))].mean()) for _ in range(repeats)]
    return float(d.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def run_image(output, path=None, sha256=None, terms_confirmed=False, seed=41, *, data_seed=None):
    from scipy.special import expit

    start = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if path:
        splits, digest = load_binary_npz(path, sha256 or "", terms_confirmed=terms_confirmed)
    else:
        splits, digest = toy_splits(data_seed), None
    train, val, test = splits["train"], splits["val"], splits["test"]
    model = TinyCNN.initialize(seed).fit(train.images, train.labels, seed=seed)
    val_logits = model.logits(val.images)
    scaler = TemperatureScaler.fit(val_logits, val.labels)
    thresholds = {}
    for method, p in [("raw", expit(val_logits)), ("calibrated", scaler.predict(val_logits))]:
        thresholds[method] = float(np.quantile(np.maximum(p, 1-p), .2))
    config = {"experiment": "image_corruption_pilot", "data_sha256": digest,
              "model_contract": "tiny-cnn-v1", "seed": seed, "data_seed": data_seed, "epochs": 12,
              "severities": [1, 2, 3], "corruptions": ["noise", "blur", "contrast"],
              "target_validation_coverage": .8, "bootstrap_repeats": 250,
              "grouping": "synthetic" if not path else "unknown"}
    config["model_parameter_sha256"] = stable_hash({
        key: array_hash(getattr(model, key)) for key in ("kernel", "bias", "head", "intercept")
    })
    config["split_sizes"] = {role: len(split.labels) for role, split in splits.items()}
    hashes = {role + "-images": array_hash(s.images) for role, s in splits.items()}
    hashes.update({role + "-labels": array_hash(s.labels) for role, s in splits.items()})
    clean_logits = model.logits(test.images)
    clean = {"raw": expit(clean_logits), "calibrated": scaler.predict(clean_logits)}
    conditions = [("clean", 0, test.images)]
    for kind in config["corruptions"]:
        for severity in config["severities"]:
            conditions.append((kind, severity, corrupt(test.images, kind, severity, data_seed + 8)))
    rows, cases, bins, curves = [], [], [], []
    for kind, severity, x in conditions:
        hashes[f"{kind}-{severity}"] = array_hash(x)
        logits = model.logits(x)
        for method, p in [("raw", expit(logits)), ("calibrated", scaler.predict(logits))]:
            curve = risk_coverage(test.labels, p)
            delta, lo, hi = paired_brier_delta(test.labels, clean[method], p, seed)
            common = {"corruption": kind, "severity": severity, "method": method}
            rows.append({**common, **binary_metrics(test.labels, p),
                         **selective_metrics(test.labels, p, thresholds[method]),
                         "confidence_threshold": thresholds[method], "aurc": aurc(curve),
                         "paired_delta_brier": delta, "image_bootstrap_ci_low": lo,
                         "image_bootstrap_ci_high": hi})
            cases.extend({**common, "case": cid, "label": int(y), "probability": float(pred)}
                         for cid, y, pred in zip(test.ids, test.labels, p))
            bins.extend({**common, **b} for b in calibration_bins(test.labels, p))
            curves.extend({**common, **r} for r in curve)
    write_run(output, config, rows, cases, hashes, perf_counter() - start, [
        "Custom controlled corruptions, not MedMNIST-C reproduction.",
        "Single training seed, image-level paired bootstrap; patient or site grouping unavailable.",
        "Temperature fitted only on clean validation logits; confidence thresholds transported unchanged.",
        "Synthetic shapes only; no medical dataset accessed." if not path else "Local image benchmark; not clinical validation.",
    ], synthetic=not bool(path))
    model.save(output / "tiny_cnn.npz")
    write_csv(output / "calibration_bins.csv", bins)
    write_csv(output / "risk_coverage.csv", curves)
    import json

    (output / "calibration.json").write_text(json.dumps({
        "temperature": scaler.temperature, "validation_n": len(val.labels),
        "validation_thresholds": thresholds, "validation_images_hash": hashes["val-images"],
    }, indent=2) + "\n")
    return rows
