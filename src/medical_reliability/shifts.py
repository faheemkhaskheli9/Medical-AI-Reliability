"""Synthetic shifts with known mechanisms, never claimed as clinical data."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Cohort:
    x: np.ndarray
    y: np.ndarray
    shift: str
    ids: tuple[str, ...]


def generate(n, seed, role, *, covariate=0., conditional=0.):
    if n < 2:
        raise ValueError("at least two examples required")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    x[:, 0] += covariate
    p = expit((1.8 - conditional) * x[:, 0] - .8 * x[:, 1])
    y = (rng.random(n) < p).astype(int)
    return Cohort(x, y, role, tuple(f"{role}-{idx:05}" for idx in range(n)))


def null_shift(cohort, offset=5.):
    """Frozen baseline uses only first two columns; change unused column."""
    x = cohort.x.copy()
    x[:, 2] += offset
    return Cohort(x, cohort.y.copy(), "output_null", cohort.ids)


def prior_shift(n, seed, prevalence=.8):
    """Sample class strata without replacement; preserve within-class sampling."""
    if not 0 < prevalence < 1 or n < 2:
        raise ValueError("invalid prior shift")
    pool = generate(n * 10, seed, "prior_pool")
    rng = np.random.default_rng(seed + 1)
    positives = np.flatnonzero(pool.y == 1)
    negatives = np.flatnonzero(pool.y == 0)
    n_pos = round(n * prevalence)
    idx = rng.permutation(np.concatenate([
        rng.choice(positives, n_pos, replace=False),
        rng.choice(negatives, n - n_pos, replace=False),
    ]))
    return Cohort(pool.x[idx], pool.y[idx], "prior",
                  tuple(pool.ids[i] for i in idx))


def verify_disjoint(*cohorts):
    seen = set()
    for c in cohorts:
        if len(c.ids) != len(c.x) or len(c.y) != len(c.x) or len(set(c.ids)) != len(c.ids):
            raise ValueError("invalid cohort identifiers")
        if seen.intersection(c.ids):
            raise ValueError("split overlap")
        seen.update(c.ids)
