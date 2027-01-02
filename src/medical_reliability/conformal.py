"""Split-conformal classification set coverage under shift (finite-sample & shift pitfalls).

Implements Least Ambiguous Set-Valued Classifier (LAC) split conformal prediction with
exact finite-sample quantiles across repeated calibration splits. Separates marginal
coverage, class-conditional coverage, and set cardinality (empty/singleton/ambiguous),
explicitly distinguishing exchangeable conditions from distribution shifts where
coverage guarantees do not hold. Not clinical software.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from .calibration import TemperatureScaler
from .reporting import array_hash, write_run
from .shifts import generate, null_shift, prior_shift


@dataclass(frozen=True)
class SplitConformalClassifier:
    alpha: float
    quantile_threshold: float
    n_cal: int

    @classmethod
    def fit(cls, cal_probs: np.ndarray, cal_labels: np.ndarray, *, alpha: float = 0.10) -> "SplitConformalClassifier":
        p = np.asarray(cal_probs, dtype=float)
        y = np.asarray(cal_labels, dtype=int)
        if p.ndim != 1 or p.shape != y.shape or len(p) < 5 or not np.isfinite(p).all():
            raise ValueError("finite matching calibration vectors (n >= 5) required")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("binary labels required")
        # LAC nonconformity score: 1 - p(y_true | x)
        p_true = np.where(y == 1, p, 1.0 - p)
        scores = 1.0 - p_true
        n = len(scores)
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
        q = float(np.quantile(scores, level, method="higher"))
        return cls(alpha=float(alpha), quantile_threshold=q, n_cal=n)

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """Return boolean array of shape (n, 2) indicating inclusion of class 0 and class 1."""
        p = np.asarray(probs, dtype=float)
        if p.ndim != 1 or not np.isfinite(p).all():
            raise ValueError("finite 1-D probability vector required")
        inc0 = (1.0 - (1.0 - p)) <= self.quantile_threshold  # p <= q
        inc1 = (1.0 - p) <= self.quantile_threshold
        return np.column_stack([inc0, inc1])

    def evaluate(self, probs: np.ndarray, labels: np.ndarray) -> dict[str, float | int | None]:
        y = np.asarray(labels, dtype=int)
        sets = self.predict_sets(probs)
        covered = sets[np.arange(len(y)), y]
        sizes = sets.sum(axis=1)
        m0 = y == 0
        m1 = y == 1
        c0 = float(np.mean(covered[m0])) if np.any(m0) else None
        c1 = float(np.mean(covered[m1])) if np.any(m1) else None
        gap = abs(c1 - c0) if (c0 is not None and c1 is not None) else None
        return {
            "n": int(len(y)),
            "target_coverage": float(1.0 - self.alpha),
            "marginal_coverage": float(np.mean(covered)),
            "class0_coverage": c0,
            "class1_coverage": c1,
            "class_coverage_gap": gap,
            "mean_set_size": float(np.mean(sizes)),
            "empty_set_rate": float(np.mean(sizes == 0)),
            "singleton_rate": float(np.mean(sizes == 1)),
            "ambiguous_set_rate": float(np.mean(sizes == 2)),
        }


def run_conformal(
    output,
    *,
    seed: int = 23,
    alphas: tuple[float, ...] = (0.05, 0.10),
    n_cal_repeats: int = 5,
    cal_n: int = 200,
    test_n: int = 300,
) -> list[dict]:
    """Evaluate split-conformal coverage, class-conditional gaps, and set sizes under shift."""
    if n_cal_repeats < 2:
        raise ValueError("n_cal_repeats must be >= 2")
    t0 = perf_counter()

    train = generate(800, seed, "train")
    val_temp = generate(250, seed + 1, "val_temp")
    model = LogisticRegression(random_state=seed).fit(train.x[:, :2], train.y)

    def raw_logits(x):
        return model.decision_function(x[:, :2]) * 1.8

    scaler = TemperatureScaler.fit(raw_logits(val_temp.x), val_temp.y)

    def predict_fn(x):
        return scaler.predict(raw_logits(x))

    # Fixed evaluation cohorts across clean, output-null, covariate, prior, and conditional shift
    eval_cohorts = [
        ("clean", True, generate(test_n, seed + 200, "clean")),
        ("output_null", True, null_shift(generate(test_n, seed + 201, "output_null"), offset=3.0)),
        ("covariate_shift", False, generate(test_n, seed + 202, "covariate", covariate=2.0)),
        ("prior_shift", False, prior_shift(test_n, seed + 203, prevalence=0.80)),
        ("conditional_shift", False, generate(test_n, seed + 204, "conditional", conditional=3.2)),
    ]

    hashes = {
        "train": array_hash(np.column_stack([train.x, train.y])),
        "val_temp": array_hash(np.column_stack([val_temp.x, val_temp.y])),
    }
    for cname, _, cohort in eval_cohorts:
        hashes[f"eval-{cname}"] = array_hash(np.column_stack([cohort.x, cohort.y]))

    cases = []
    rows = []
    for alpha in alphas:
        per_cond: dict[str, list[dict]] = {cname: [] for cname, _, _ in eval_cohorts}
        for r_idx in range(n_cal_repeats):
            cal = generate(cal_n, seed + 50 + r_idx * 13, f"cal-{r_idx}")
            cp = SplitConformalClassifier.fit(predict_fn(cal.x), cal.y, alpha=alpha)
            for cname, exch, cohort in eval_cohorts:
                ev = cp.evaluate(predict_fn(cohort.x), cohort.y)
                rec = {
                    "condition": cname,
                    "method": f"split_conformal_a{alpha:.2f}",
                    "alpha": float(alpha),
                    "cal_repeat": r_idx,
                    "exchangeable": exch,
                    "quantile_threshold": cp.quantile_threshold,
                    **ev,
                }
                cases.append(rec)
                per_cond[cname].append(rec)

        for cname, exch, _ in eval_cohorts:
            sub = per_cond[cname]
            covs = [r["marginal_coverage"] for r in sub]
            c0s = [r["class0_coverage"] for r in sub if r["class0_coverage"] is not None]
            c1s = [r["class1_coverage"] for r in sub if r["class1_coverage"] is not None]
            gaps = [r["class_coverage_gap"] for r in sub if r["class_coverage_gap"] is not None]
            rows.append({
                "condition": cname,
                "method": f"split_conformal_a{alpha:.2f}",
                "alpha": float(alpha),
                "target_coverage": float(1.0 - alpha),
                "exchangeable": exch,
                "n_cal_repeats": n_cal_repeats,
                "mean_marginal_coverage": float(np.mean(covs)),
                "sd_marginal_coverage": float(np.std(covs, ddof=1)),
                "mean_class0_coverage": float(np.mean(c0s)) if c0s else None,
                "mean_class1_coverage": float(np.mean(c1s)) if c1s else None,
                "mean_class_coverage_gap": float(np.mean(gaps)) if gaps else None,
                "mean_set_size": float(np.mean([r["mean_set_size"] for r in sub])),
                "mean_empty_set_rate": float(np.mean([r["empty_set_rate"] for r in sub])),
                "mean_singleton_rate": float(np.mean([r["singleton_rate"] for r in sub])),
                "mean_ambiguous_set_rate": float(np.mean([r["ambiguous_set_rate"] for r in sub])),
            })

    config = {
        "experiment": "conformal_set_coverage_pitfalls",
        "seed": seed,
        "alphas": list(alphas),
        "n_cal_repeats": n_cal_repeats,
        "cal_n": cal_n,
        "test_n": test_n,
    }
    limitations = [
        "Split-conformal marginal coverage guarantees require exchangeability and fail under uncontrolled distribution shift.",
        "Marginal coverage can hide class-conditional coverage gaps (especially under prior or subgroup shift).",
        "Conformal set coverage is distinct from selective prediction and does not guarantee clinical safety.",
        "Synthetic tabular benchmark only; not clinical validation.",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
