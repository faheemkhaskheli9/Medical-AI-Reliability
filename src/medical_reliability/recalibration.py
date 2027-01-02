"""Post-deployment recalibration under shift: label-free BBSE vs. small-sample labeled refitting.

Compares five strategies across four synthetic shift regimes (``no_shift``, ``prior_shift``,
``covariate_shift``, ``conditional_shift``):
  1. ``frozen_id_platt``: source validation Platt calibration (no target adaptation)
  2. ``bbse_prior_adjust``: label-free Black-Box Shift Estimation (Lipton et al. 2018)
     prior-ratio reweighting applied to frozen ID probabilities
  3. ``recal_platt_n20``: labeled target-slice Platt refit with ``n=20`` (flagged ``inconclusive_small_n``)
  4. ``recal_platt_n50``: labeled target-slice Platt refit with ``n=50``
  5. ``recal_platt_n200``: labeled target-slice Platt refit with ``n=200``

Demonstrates that label-free BBSE improves calibration under pure prior shift without
target labels, but violates its assumption under conditional shift; conversely, small-n
labeled recalibration (n=20) can overfit and is flagged as underpowered. Research software only.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from .calibration import PlattScaler
from .metrics import binary_metrics
from .reporting import array_hash, write_run
from .shifts import generate, prior_shift, verify_disjoint


def estimate_bbse_weights(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    target_probs: np.ndarray,
    *,
    threshold: float = 0.5,
    min_weight: float = 0.05,
    max_weight: float = 20.0,
) -> tuple[np.ndarray, float]:
    """Estimate class importance weights w_y = P_tgt(Y=y)/P_src(Y=y) via BBSE without target labels."""
    vp = np.asarray(val_probs, dtype=float)
    vy = np.asarray(val_labels, dtype=int)
    tp = np.asarray(target_probs, dtype=float)
    vhat = (vp >= threshold).astype(int)
    that = (tp >= threshold).astype(int)

    # Joint confusion matrix C[pred, true] = P_src(Yhat=pred, Y=true)
    conf = np.zeros((2, 2), dtype=float)
    for pred_c in (0, 1):
        for true_c in (0, 1):
            conf[pred_c, true_c] = float(np.mean((vhat == pred_c) & (vy == true_c)))
    mu_tgt = np.array([float(np.mean(that == 0)), float(np.mean(that == 1))], dtype=float)

    cond = float(np.linalg.cond(conf)) if np.all(np.isfinite(conf)) else float("inf")
    if not np.isfinite(cond) or cond > 1e4:
        conf_reg = conf + 1e-3 * np.eye(2)
        w = np.linalg.solve(conf_reg, mu_tgt)
    else:
        w = np.linalg.solve(conf, mu_tgt)
    w = np.clip(w, min_weight, max_weight)
    return w, cond


def apply_prior_weights(probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply Bayes-rule class importance weights w=[w0, w1] to calibrated source probabilities."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)
    num = weights[1] * p
    den = num + weights[0] * (1.0 - p)
    return np.clip(num / np.maximum(den, 1e-12), 1e-7, 1.0 - 1e-7)


def run_recalibration_audit(
    output,
    *,
    seed: int = 37,
    min_recal_n: int = 30,
    recal_sizes: tuple[int, ...] = (20, 50, 200),
    test_n: int = 400,
) -> list[dict]:
    """Evaluate frozen ID calibration, BBSE prior adjustment, and labeled target recalibration."""
    t0 = perf_counter()
    train = generate(800, seed, "train")
    val = generate(400, seed + 1, "val")
    verify_disjoint(train, val)

    model = LogisticRegression(random_state=seed).fit(train.x[:, :2], train.y)

    def raw_logits(x: np.ndarray) -> np.ndarray:
        return model.decision_function(x[:, :2]) * 1.5

    val_logits = raw_logits(val.x)
    id_cal = PlattScaler.fit(val_logits, val.y)
    val_probs = id_cal.predict(val_logits)

    from .shifts import Cohort

    def _retag(c: Cohort, prefix: str) -> Cohort:
        return Cohort(c.x, c.y, c.shift, tuple(f"{prefix}-{cid}" for cid in c.ids))

    max_recal = max(recal_sizes)
    regimes = [
        ("no_shift", generate(max_recal, seed + 10, "recal_clean"), generate(test_n, seed + 11, "test_clean")),
        (
            "prior_shift",
            _retag(prior_shift(max_recal, seed + 20, prevalence=0.82), "recal_prior"),
            _retag(prior_shift(test_n, seed + 25, prevalence=0.82), "test_prior"),
        ),
        (
            "covariate_shift",
            generate(max_recal, seed + 30, "recal_cov", covariate=1.5),
            generate(test_n, seed + 31, "test_cov", covariate=1.5),
        ),
        (
            "conditional_shift",
            generate(max_recal, seed + 40, "recal_cond", conditional=1.3),
            generate(test_n, seed + 41, "test_cond", conditional=1.3),
        ),
    ]

    rows: list[dict] = []
    cases: list[dict] = []

    for regime_name, recal_pool, test_cohort in regimes:
        verify_disjoint(train, val, recal_pool, test_cohort)
        test_logits = raw_logits(test_cohort.x)
        frozen_probs = id_cal.predict(test_logits)
        frozen_metrics = binary_metrics(test_cohort.y, frozen_probs)

        # Label-free BBSE using unlabeled test/target probabilities
        recal_pool_probs = id_cal.predict(raw_logits(recal_pool.x))
        bbse_w, bbse_cond = estimate_bbse_weights(val_probs, val.y, recal_pool_probs)
        bbse_probs = apply_prior_weights(frozen_probs, bbse_w)

        method_outputs: list[tuple[str, np.ndarray, int, bool, bool]] = [
            ("frozen_id_platt", frozen_probs, 0, False, False),
            ("bbse_prior_adjust", bbse_probs, 0, True, False),
        ]

        recal_pool_logits = raw_logits(recal_pool.x)
        for n_rec in recal_sizes:
            sub_z = recal_pool_logits[:n_rec]
            sub_y = recal_pool.y[:n_rec]
            inconclusive = bool(n_rec < min_recal_n)
            if len(np.unique(sub_y)) == 2:
                cal = PlattScaler.fit(sub_z, sub_y)
                probs = cal.predict(test_logits)
            else:
                probs = frozen_probs
                inconclusive = True
            method_outputs.append((f"recal_platt_n{n_rec}", probs, int(n_rec), False, inconclusive))

        for method_name, probs, n_labels_used, label_free, inconclusive in method_outputs:
            m = binary_metrics(test_cohort.y, probs)
            rows.append({
                "shift": regime_name,
                "method": method_name,
                "n_test": len(test_cohort.y),
                "target_prevalence": float(np.mean(test_cohort.y)),
                "n_target_labels_used": n_labels_used,
                "label_free": label_free,
                "inconclusive_small_n": inconclusive,
                "auroc": m["auroc"],
                "brier": m["brier"],
                "nll": m["nll"],
                "ece": m["ece"],
                "delta_brier_vs_frozen": float(m["brier"] - frozen_metrics["brier"]),
                "delta_ece_vs_frozen": float(m["ece"] - frozen_metrics["ece"]),
                "bbse_weight_pos": float(bbse_w[1]) if method_name == "bbse_prior_adjust" else None,
                "bbse_cond": bbse_cond if method_name == "bbse_prior_adjust" else None,
            })

            for i in range(len(test_cohort.y)):
                cases.append({
                    "shift": regime_name,
                    "method": method_name,
                    "case": test_cohort.ids[i],
                    "label": int(test_cohort.y[i]),
                    "pred_prob": float(probs[i]),
                    "abs_error": float(abs(test_cohort.y[i] - probs[i])),
                })

    config = {
        "benchmark": "recalibration_under_shift",
        "seed": seed,
        "min_recal_n": min_recal_n,
        "recal_sizes": list(recal_sizes),
        "test_n": test_n,
    }
    input_hashes = {
        "train_x": array_hash(train.x),
        "train_y": array_hash(train.y),
        "val_x": array_hash(val.x),
        "val_y": array_hash(val.y),
        **{f"test_{name}_x": array_hash(tc.x) for name, _, tc in regimes},
    }
    limitations = [
        "Synthetic 3-feature shift fixtures only; not a clinical recalibration protocol.",
        "BBSE assumes pure label/prior shift P_tgt(X|Y) = P_src(X|Y) and can mis-calibrate under conditional or covariate shift.",
        f"Target recalibration slices with n < {min_recal_n} are flagged inconclusive_small_n=True to warn against small-sample overfitting.",
    ]
    write_run(output, config, rows, cases, input_hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
