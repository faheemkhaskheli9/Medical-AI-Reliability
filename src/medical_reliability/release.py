"""REL-017: candidate model release regression suite (pass / fail / inconclusive).

Evaluates candidate models against a frozen baseline on locked clean and shifted slices
using predeclared tolerances. Explicitly flags underpowered slices as ``inconclusive``
rather than silently passing. Never performs automated deployment.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .calibration import TemperatureScaler
from .metrics import binary_metrics, selective_metrics
from .reporting import array_hash, write_run
from .shifts import generate, verify_disjoint


@dataclass(frozen=True)
class GatePolicy:
    max_auroc_drop: float = 0.02
    max_brier_increase: float = 0.015
    max_ece_increase: float = 0.03
    max_accepted_error_increase: float = 0.02
    min_slice_n: int = 30


def _check_upper_delta(name: str, slice_name: str, n: int, base_val, cand_val, max_increase: float, min_n: int) -> dict:
    if n < min_n or base_val is None or cand_val is None:
        return {
            "slice": slice_name, "check": name, "n": n,
            "baseline": base_val, "candidate": cand_val, "delta": None,
            "limit": max_increase, "verdict": "inconclusive",
        }
    delta = float(cand_val) - float(base_val)
    return {
        "slice": slice_name, "check": name, "n": n,
        "baseline": float(base_val), "candidate": float(cand_val), "delta": delta,
        "limit": max_increase, "verdict": "pass" if delta <= max_increase else "fail",
    }


def _check_lower_delta(name: str, slice_name: str, n: int, base_val, cand_val, max_drop: float, min_n: int) -> dict:
    if n < min_n or base_val is None or cand_val is None:
        return {
            "slice": slice_name, "check": name, "n": n,
            "baseline": base_val, "candidate": cand_val, "delta": None,
            "limit": -max_drop, "verdict": "inconclusive",
        }
    delta = float(cand_val) - float(base_val)
    return {
        "slice": slice_name, "check": name, "n": n,
        "baseline": float(base_val), "candidate": float(cand_val), "delta": delta,
        "limit": -max_drop, "verdict": "pass" if delta >= -max_drop else "fail",
    }


def evaluate_release_gate(
    baseline_slices: dict[str, dict],
    candidate_slices: dict[str, dict],
    policy: GatePolicy = GatePolicy(),
) -> dict:
    """Compare candidate against baseline across locked slices; return pass/fail/inconclusive."""
    if set(baseline_slices) != set(candidate_slices) or not baseline_slices:
        raise ValueError("baseline and candidate must cover identical non-empty slices")
    checks = []
    for slice_name in sorted(baseline_slices):
        b, c = baseline_slices[slice_name], candidate_slices[slice_name]
        n = int(min(b["n"], c["n"]))
        checks.append(_check_lower_delta(
            "auroc", slice_name, n, b.get("auroc"), c.get("auroc"),
            policy.max_auroc_drop, policy.min_slice_n,
        ))
        checks.append(_check_upper_delta(
            "brier", slice_name, n, b.get("brier"), c.get("brier"),
            policy.max_brier_increase, policy.min_slice_n,
        ))
        checks.append(_check_upper_delta(
            "ece", slice_name, n, b.get("ece"), c.get("ece"),
            policy.max_ece_increase, policy.min_slice_n,
        ))
        checks.append(_check_upper_delta(
            "accepted_error", slice_name, int(min(b.get("accepted_n", 0), c.get("accepted_n", 0))),
            b.get("accepted_error"), c.get("accepted_error"),
            policy.max_accepted_error_increase, max(10, policy.min_slice_n // 2),
        ))

    verdicts = {chk["verdict"] for chk in checks}
    if "fail" in verdicts:
        overall = "fail"
    elif "inconclusive" in verdicts:
        overall = "inconclusive"
    else:
        overall = "pass"
    failed = [f"{chk['slice']}:{chk['check']}" for chk in checks if chk["verdict"] == "fail"]
    inconclusive = [f"{chk['slice']}:{chk['check']}" for chk in checks if chk["verdict"] == "inconclusive"]
    return {
        "verdict": overall,
        "auto_deploy": False,
        "n_checks": len(checks),
        "n_pass": sum(chk["verdict"] == "pass" for chk in checks),
        "n_fail": len(failed),
        "n_inconclusive": len(inconclusive),
        "failed_checks": ";".join(failed),
        "inconclusive_checks": ";".join(inconclusive),
        "checks": checks,
    }


def _score_slices(predict_fn, val_x, slices: dict, target_coverage: float = 0.8) -> dict[str, dict]:
    val_p = predict_fn(val_x)
    conf_thresh = float(np.quantile(np.maximum(val_p, 1.0 - val_p), 1.0 - target_coverage))
    out = {}
    for name, cohort in slices.items():
        p = predict_fn(cohort.x)
        out[name] = {
            **binary_metrics(cohort.y, p),
            **selective_metrics(cohort.y, p, conf_thresh),
        }
    return out


def run_release_suite(output, *, seed: int = 19, policy: GatePolicy = GatePolicy()):
    """Run planted-regression release gate suite against a frozen calibrated baseline."""
    t0 = perf_counter()
    train = generate(800, seed, "train")
    val = generate(300, seed + 1, "val")
    clean = generate(300, seed + 2, "clean")
    shifted = generate(300, seed + 3, "covariate_1.5", covariate=1.5)
    tiny_slice = generate(12, seed + 4, "underpowered_slice")
    verify_disjoint(train, val, clean, shifted, tiny_slice)

    base_model = LogisticRegression(random_state=seed).fit(train.x[:, :2], train.y)
    base_scaler = TemperatureScaler.fit(base_model.decision_function(val.x[:, :2]), val.y)

    def base_predict(x):
        return base_scaler.predict(base_model.decision_function(x[:, :2]))

    # Planted candidate 1: equivalent retrained model (different seed) -> expect pass
    eq_model = LogisticRegression(random_state=seed + 7).fit(train.x[:, :2], train.y)
    eq_scaler = TemperatureScaler.fit(eq_model.decision_function(val.x[:, :2]), val.y)

    def eq_predict(x):
        return eq_scaler.predict(eq_model.decision_function(x[:, :2]))

    # Planted candidate 2: identical AUROC, severely miscalibrated logits -> expect fail (H5)
    def miscal_predict(x):
        return expit(base_model.decision_function(x[:, :2]) * 4.5)

    # Planted candidate 3: degraded discrimination on shifted slice -> expect fail
    def shift_fragile_predict(x):
        z = base_model.decision_function(x[:, :2]) - 1.4 * np.maximum(x[:, 0] - 1.0, 0.0)
        return base_scaler.predict(z)

    # Planted candidate 4: biased decision boundary harming accepted error -> expect fail
    def biased_predict(x):
        return base_scaler.predict(base_model.decision_function(x[:, :2]) + 1.5)

    standard_slices = {"clean": clean, "shifted": shifted}
    underpowered_slices = {"clean": clean, "underpowered_slice": tiny_slice}

    base_std = _score_slices(base_predict, val.x, standard_slices)
    base_under = _score_slices(base_predict, val.x, underpowered_slices)

    candidates = [
        ("candidate_equivalent", eq_predict, standard_slices, base_std, "pass"),
        ("candidate_miscalibrated_same_auroc", miscal_predict, standard_slices, base_std, "fail"),
        ("candidate_shift_fragile", shift_fragile_predict, standard_slices, base_std, "fail"),
        ("candidate_biased_threshold", biased_predict, standard_slices, base_std, "fail"),
        ("candidate_underpowered_slice", eq_predict, underpowered_slices, base_under, "inconclusive"),
    ]

    rows, cases = [], []
    for name, fn, sl, base_scores, expected in candidates:
        cand_scores = _score_slices(fn, val.x, sl)
        gate = evaluate_release_gate(base_scores, cand_scores, policy)
        rows.append({
            "candidate": name,
            "expected_verdict": expected,
            "actual_verdict": gate["verdict"],
            "matched_expectation": gate["verdict"] == expected,
            "auto_deploy": gate["auto_deploy"],
            "clean_auroc_baseline": base_scores["clean"]["auroc"],
            "clean_auroc_candidate": cand_scores["clean"]["auroc"],
            "clean_brier_baseline": base_scores["clean"]["brier"],
            "clean_brier_candidate": cand_scores["clean"]["brier"],
            "n_pass": gate["n_pass"],
            "n_fail": gate["n_fail"],
            "n_inconclusive": gate["n_inconclusive"],
            "failed_checks": gate["failed_checks"],
            "inconclusive_checks": gate["inconclusive_checks"],
        })
        for chk in gate["checks"]:
            cases.append({"candidate": name, "expected_verdict": expected, **chk})

    hashes = {
        c.shift: array_hash(np.column_stack([c.x, c.y]))
        for c in (train, val, clean, shifted, tiny_slice)
    }
    config = {
        "experiment": "rel017_release_regression_gate",
        "seed": seed,
        "policy": {
            "max_auroc_drop": policy.max_auroc_drop,
            "max_brier_increase": policy.max_brier_increase,
            "max_ece_increase": policy.max_ece_increase,
            "max_accepted_error_increase": policy.max_accepted_error_increase,
            "min_slice_n": policy.min_slice_n,
        },
        "auto_deploy": False,
    }
    limitations = [
        "Planted synthetic regressions only; demonstrates gate behavior, not clinical safety certification.",
        "No automated deployment; all release decisions require human review.",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
