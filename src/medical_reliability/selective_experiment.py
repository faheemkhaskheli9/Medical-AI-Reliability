"""REL-012/013 selective prediction and uncertainty benchmark (R05).

Compares single-model confidence/entropy, MC feature dropout, and multi-seed ensembles
under both validation-locked thresholds and retrospective matched coverage, on either
custom controlled corruptions or a verified local MedMNIST-C archive.
"""
from time import perf_counter

import numpy as np

from .calibration import TemperatureScaler
from .image_data import load_binary_npz, toy_splits
from .image_experiment import corrupt
from .medmnistc import load_medmnistc_zip
from .metrics import (
    aurc,
    binary_metrics,
    matched_coverage_risk,
    risk_coverage_by_score,
    selective_by_score,
)
from .reporting import array_hash, write_csv, write_run
from .uncertainty import (
    MCDropoutAdapter,
    SingleModelAdapter,
    TinyCNNEnsemble,
    selection_scores,
)


def run_selective(
    output,
    path=None,
    sha256=None,
    terms_confirmed=False,
    *,
    medmnistc_path=None,
    medmnistc_sha256=None,
    seed=41,
    data_seed=None,
    ensemble_size=5,
    mc_passes=16,
    dropout_rate=0.2,
    target_coverage=0.8,
):
    if medmnistc_path is not None and path is None:
        raise ValueError("MedMNIST-C evaluation requires the corresponding clean --dataset")
    if medmnistc_path is not None and (not medmnistc_sha256 or not terms_confirmed):
        raise ValueError("MedMNIST-C evaluation requires --medmnistc-sha256 and --confirm-data-terms")
    if ensemble_size < 2:
        raise ValueError("ensemble_size must be >= 2")
    if not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0, 1]")

    start = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if path:
        splits, digest = load_binary_npz(path, sha256 or "", terms_confirmed=terms_confirmed)
    else:
        splits, digest = toy_splits(data_seed), None
    train, val, test = splits["train"], splits["val"], splits["test"]

    ensemble_seeds = tuple(seed + i for i in range(ensemble_size))
    t_fit = perf_counter()
    ensemble_raw = TinyCNNEnsemble.fit(train.images, train.labels, seeds=ensemble_seeds)
    fit_seconds = perf_counter() - t_fit
    ensemble_cal = ensemble_raw.calibrate(val.images, val.labels)

    single_model = ensemble_raw.members[0]
    single_scaler = TemperatureScaler.fit(single_model.logits(val.images), val.labels)

    adapters = [
        ("single_raw", SingleModelAdapter(single_model, None), False),
        ("single_calibrated", SingleModelAdapter(single_model, single_scaler), False),
        ("mc_dropout_raw", MCDropoutAdapter(single_model, None, mc_passes, dropout_rate, seed + 100), True),
        ("mc_dropout_calibrated", MCDropoutAdapter(single_model, single_scaler, mc_passes, dropout_rate, seed + 100), True),
        ("ensemble_raw", ensemble_raw, True),
        ("ensemble_calibrated", ensemble_cal, True),
    ]

    val_thresholds: dict[tuple[str, str], float] = {}
    for model_name, adapter, include_epistemic in adapters:
        val_summary = adapter.predict_summary(val.images)
        for score_name, val_score in selection_scores(val_summary, include_epistemic=include_epistemic).items():
            val_thresholds[(model_name, score_name)] = float(
                np.quantile(val_score, 1.0 - target_coverage)
            )

    conditions = [("clean", 0, test.images)]
    medmnistc_meta = None
    if medmnistc_path is not None:
        loaded, medmnistc_meta = load_medmnistc_zip(
            medmnistc_path,
            medmnistc_sha256,
            test.labels,
            terms_confirmed=terms_confirmed,
            target_size=28,
        )
        for cond in loaded:
            conditions.append((cond.corruption, cond.severity, cond.images))
        corruption_source = "medmnistc_archive"
    else:
        for kind in ("noise", "blur", "contrast"):
            for severity in (1, 2, 3):
                conditions.append((kind, severity, corrupt(test.images, kind, severity, data_seed + 8)))
        corruption_source = "custom_controlled"

    hashes = {role + "-images": array_hash(s.images) for role, s in splits.items()}
    hashes.update({role + "-labels": array_hash(s.labels) for role, s in splits.items()})

    rows, cases, curves = [], [], []
    for kind, severity, x in conditions:
        hashes[f"{kind}-{severity}"] = array_hash(x)
        for model_name, adapter, include_epistemic in adapters:
            summary = adapter.predict_summary(x)
            p = summary["mean_prob"]
            b_metrics = binary_metrics(test.labels, p)
            cases.extend(
                {
                    "corruption": kind,
                    "severity": severity,
                    "model": model_name,
                    "case": cid,
                    "label": int(y),
                    "probability": float(prob),
                    "predictive_entropy": float(pe),
                    "mutual_information": float(mi),
                    "member_std": float(ms),
                }
                for cid, y, prob, pe, mi, ms in zip(
                    test.ids,
                    test.labels,
                    p,
                    summary["predictive_entropy"],
                    summary["mutual_information"],
                    summary["member_std"],
                )
            )
            for score_name, score in selection_scores(summary, include_epistemic=include_epistemic).items():
                thresh = val_thresholds[(model_name, score_name)]
                fixed = selective_by_score(test.labels, p, score, thresh)
                matched = matched_coverage_risk(test.labels, p, score, target_coverage)
                curve = risk_coverage_by_score(test.labels, p, score)
                common = {
                    "corruption": kind,
                    "severity": severity,
                    "model": model_name,
                    "uncertainty_score": score_name,
                }
                rows.append(
                    {
                        **common,
                        **b_metrics,
                        **fixed,
                        "validation_score_threshold": thresh,
                        **matched,
                        "aurc": aurc(curve),
                        "mean_predictive_entropy": float(summary["predictive_entropy"].mean()),
                        "mean_mutual_information": float(summary["mutual_information"].mean()),
                        "mean_member_std": float(summary["member_std"].mean()),
                    }
                )
                curves.extend({**common, **pt} for pt in curve)

    config = {
        "experiment": "r05_selective_uncertainty_pilot",
        "data_sha256": digest,
        "corruption_source": corruption_source,
        "medmnistc": medmnistc_meta,
        "model_contract": "tiny-cnn-v1",
        "seed": seed,
        "data_seed": data_seed,
        "ensemble_seeds": list(ensemble_seeds),
        "mc_passes": mc_passes,
        "dropout_rate": dropout_rate,
        "target_coverage": target_coverage,
        "fit_seconds": fit_seconds,
        "grouping": "synthetic" if not path else "unknown",
        "split_sizes": {role: len(split.labels) for role, split in splits.items()},
    }
    limitations = [
        "Tiny NumPy CNN ensemble and test-time feature dropout; not modern medical foundation models.",
        "Validation thresholds are locked on clean validation data; matched coverage is retrospective on test.",
        "No patient or site grouping metadata; subgroup abstention requires explicit group labels.",
        "Official MedMNIST-C archive evaluated separately from custom corruptions."
        if medmnistc_path is not None
        else "Custom controlled corruptions, not a MedMNIST-C reproduction.",
        "Synthetic shapes only; no medical dataset accessed."
        if not path
        else "Local image benchmark; not clinical validation.",
    ]
    write_run(
        output,
        config,
        rows,
        cases,
        hashes,
        perf_counter() - start,
        limitations,
        synthetic=not bool(path),
    )
    write_csv(output / "risk_coverage.csv", curves)
    return rows
