"""Subgroup calibration, minority-slice miscalibration, and underpowered-slice governance.

Demonstrates how aggregate AUROC and global post-hoc calibration can conceal severe
calibration errors on a minority subgroup with shifted intercept/base rate, while
strictly marking underpowered slices (n < min_group_n) as inconclusive rather than
overfitting group-specific calibrators. Synthetic research benchmark only.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .calibration import PlattScaler
from .metrics import binary_metrics, selective_metrics
from .reporting import array_hash, write_run


@dataclass(frozen=True)
class SubgroupCohort:
    x: np.ndarray
    y: np.ndarray
    groups: tuple[str, ...]
    ids: tuple[str, ...]


def generate_subgroup_cohort(
    seed: int,
    role: str,
    *,
    n_majority: int,
    n_minority: int,
    n_small: int,
) -> SubgroupCohort:
    """Generate a synthetic cohort with majority, shifted-intercept minority, and small-n slices."""
    rng = np.random.default_rng(seed)
    xs, ys, gs, ids = [], [], [], []
    specs = [
        ("majority", n_majority, 0.0, 1.8),
        ("minority_shifted", n_minority, -1.6, 1.8),
        ("small_underpowered", n_small, -0.8, 1.5),
    ]
    idx = 0
    for gname, count, intercept_shift, slope in specs:
        x = rng.normal(size=(count, 3))
        p = expit(slope * x[:, 0] - 0.8 * x[:, 1] + intercept_shift)
        y = (rng.random(count) < p).astype(int)
        # Ensure both classes exist when count >= 6
        if count >= 6 and len(np.unique(y)) < 2:
            y[0] = 0
            y[1] = 1
        xs.append(x)
        ys.append(y)
        gs.extend([gname] * count)
        ids.extend([f"{role}-{gname}-{idx + k:04d}" for k in range(count)])
        idx += count
    return SubgroupCohort(
        x=np.vstack(xs),
        y=np.concatenate(ys),
        groups=tuple(gs),
        ids=tuple(ids),
    )


def run_subgroup_benchmark(
    output,
    *,
    seed: int = 29,
    min_group_n: int = 30,
) -> list[dict]:
    """Compare raw, global Platt, and validation-only subgroup Platt calibration across slices."""
    t0 = perf_counter()
    train = generate_subgroup_cohort(seed, "train", n_majority=600, n_minority=150, n_small=20)
    val = generate_subgroup_cohort(seed + 1, "val", n_majority=240, n_minority=80, n_small=12)
    test = generate_subgroup_cohort(seed + 2, "test", n_majority=240, n_minority=80, n_small=12)

    # Model uses only features x[:, :2] without group indicator (simulating unmodeled subgroup shift)
    model = LogisticRegression(random_state=seed).fit(train.x[:, :2], train.y)

    def raw_logits(x: np.ndarray) -> np.ndarray:
        return model.decision_function(x[:, :2]) * 1.6

    val_logits = raw_logits(val.x)
    global_cal = PlattScaler.fit(val_logits, val.y)

    # Fit subgroup-specific Platt calibrators strictly on validation slices with n >= min_group_n
    subgroup_cals: dict[str, PlattScaler] = {}
    val_groups = np.asarray(val.groups)
    for g in ("majority", "minority_shifted", "small_underpowered"):
        mask = val_groups == g
        if int(np.sum(mask)) >= min_group_n and len(np.unique(val.y[mask])) == 2:
            subgroup_cals[g] = PlattScaler.fit(val_logits[mask], val.y[mask])
        else:
            subgroup_cals[g] = global_cal

    def predict_method(method: str, cohort: SubgroupCohort) -> np.ndarray:
        z = raw_logits(cohort.x)
        if method == "raw":
            return expit(z)
        if method == "global_platt":
            return global_cal.predict(z)
        if method == "subgroup_platt":
            out = np.empty(len(z), dtype=float)
            g_arr = np.asarray(cohort.groups)
            for g in ("majority", "minority_shifted", "small_underpowered"):
                m = g_arr == g
                if np.any(m):
                    out[m] = subgroup_cals[g].predict(z[m])
            return out
        raise ValueError(f"unknown method: {method}")

    methods = ("raw", "global_platt", "subgroup_platt")
    thresholds = {}
    for m in methods:
        vp = predict_method(m, val)
        thresholds[m] = float(np.quantile(np.maximum(vp, 1.0 - vp), 0.2))

    test_groups = np.asarray(test.groups)
    slices = (
        ("aggregate", np.ones(len(test.y), dtype=bool)),
        ("majority", test_groups == "majority"),
        ("minority_shifted", test_groups == "minority_shifted"),
        ("small_underpowered", test_groups == "small_underpowered"),
    )

    rows = []
    cases = []
    for method in methods:
        probs = predict_method(method, test)
        for sname, smask in slices:
            n_slice = int(np.sum(smask))
            bm = binary_metrics(test.y[smask], probs[smask])
            sm = selective_metrics(test.y[smask], probs[smask], thresholds[method])
            powered = n_slice >= min_group_n
            rows.append({
                "condition": sname,
                "method": method,
                "powered": powered,
                "subgroup_calibrator_fitted": bool(sname in subgroup_cals and sname != "small_underpowered")
                if method == "subgroup_platt" else False,
                **bm,
                **sm,
                "confidence_threshold": thresholds[method],
                "status": "inconclusive" if not powered else bm["status"],
            })
        for cid, g, y_i, p_i in zip(test.ids, test.groups, test.y, probs):
            cases.append({
                "condition": g,
                "method": method,
                "case": cid,
                "label": int(y_i),
                "probability": float(p_i),
                "correct": bool((p_i >= 0.5) == bool(y_i)),
            })

    hashes = {
        "train": array_hash(np.column_stack([train.x, train.y])),
        "val": array_hash(np.column_stack([val.x, val.y])),
        "test": array_hash(np.column_stack([test.x, test.y])),
    }
    config = {
        "experiment": "subgroup_calibration_benchmark",
        "seed": seed,
        "min_group_n": min_group_n,
        "methods": list(methods),
        "slices": [s[0] for s in slices],
        "global_platt": {"slope": global_cal.slope, "intercept": global_cal.intercept},
    }
    limitations = [
        "Synthetic subgroup shift benchmark; not real demographic or clinical subgroup data.",
        "Slices with n < min_group_n are marked inconclusive and never fit group-specific calibrators.",
        "Group-aware recalibration requires verified group labels at inference time, which may be unavailable or sensitive.",
        "No clinical validation or fairness certification.",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
