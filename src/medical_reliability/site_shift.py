"""Multi-site shift adapter (WILDS Camelyon17 schema) and ERM vs. Group DRO harness (REL-010/011, R04)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from .calibration import TemperatureScaler
from .image_model import TinyCNN
from .metrics import aurc, binary_metrics, risk_coverage, selective_metrics
from .reporting import array_hash, stable_hash, write_run

OFFICIAL_ROLES = ("train", "id_val", "ood_val", "ood_test")


@dataclass(frozen=True)
class SiteSplit:
    images: np.ndarray
    labels: np.ndarray
    sites: np.ndarray
    slides: np.ndarray
    ids: tuple[str, ...]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_grayscale_28(images: np.ndarray) -> np.ndarray:
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[-1] in (1, 3):
        arr = arr.mean(axis=-1)
    if arr.ndim != 3 or not np.isfinite(arr).all():
        raise ValueError("expected finite (N, H, W) or (N, H, W, C) image array")
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.shape[1:] != (28, 28):
        # Exact deterministic area-average / block resize to 28x28 via nearest bin averaging.
        h, w = arr.shape[1], arr.shape[2]
        if h < 28 or w < 28:
            raise ValueError("images must be at least 28x28")
        row_edges = np.linspace(0, h, 29, dtype=int)
        col_edges = np.linspace(0, w, 29, dtype=int)
        out = np.empty((len(arr), 28, 28), dtype=np.float32)
        for r in range(28):
            for c in range(28):
                out[:, r, c] = arr[:, row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1]].mean(axis=(1, 2))
        arr = out
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def validate_site_splits(splits: dict[str, SiteSplit]) -> None:
    """Enforce WILDS Camelyon17 site-role and slide-level disjointness."""
    missing = [role for role in OFFICIAL_ROLES if role not in splits]
    if missing:
        raise ValueError(f"missing required site splits: {missing}")

    seen_slides: dict[int, str] = {}
    for role in OFFICIAL_ROLES:
        sp = splits[role]
        n = len(sp.labels)
        if n < 2 or len(sp.images) != n or len(sp.sites) != n or len(sp.slides) != n:
            raise ValueError(f"split {role} has inconsistent or insufficient lengths")
        if not np.isin(sp.labels, [0, 1]).all() or len(np.unique(sp.labels)) != 2:
            raise ValueError(f"split {role} must contain both binary classes")
        for sl in np.unique(sp.slides):
            sl_int = int(sl)
            if sl_int in seen_slides:
                raise ValueError(
                    f"slide leakage detected: slide {sl_int} appears in both "
                    f"{seen_slides[sl_int]} and {role}"
                )
            seen_slides[sl_int] = role

    train_sites = set(int(s) for s in np.unique(splits["train"].sites))
    id_val_sites = set(int(s) for s in np.unique(splits["id_val"].sites))
    ood_val_sites = set(int(s) for s in np.unique(splits["ood_val"].sites))
    ood_test_sites = set(int(s) for s in np.unique(splits["ood_test"].sites))

    if len(train_sites) < 2:
        raise ValueError("train split must span at least 2 hospital sites for group-robustness evaluation")
    if not id_val_sites.issubset(train_sites):
        raise ValueError("id_val sites must be a subset of train sites")
    if train_sites & ood_val_sites:
        raise ValueError("ood_val sites must be disjoint from train sites")
    if train_sites & ood_test_sites:
        raise ValueError("ood_test sites must be disjoint from train sites")
    if ood_val_sites & ood_test_sites:
        raise ValueError("ood_val and ood_test sites must be disjoint")


def load_site_npz(path: Path, expected_sha256: str, *, terms_confirmed: bool = False) -> tuple[dict[str, SiteSplit], str]:
    """Load and verify a local site/slide-grouped NPZ archive (Camelyon17 schema)."""
    if not terms_confirmed:
        raise ValueError("terms_confirmed=True is required to load local site-shift data")
    if not expected_sha256:
        raise ValueError("expected_sha256 is required to verify local site-shift data")
    digest = _sha256_file(path)
    if digest.lower() != expected_sha256.lower():
        raise ValueError(f"SHA256 mismatch: expected {expected_sha256}, got {digest}")

    splits: dict[str, SiteSplit] = {}
    with np.load(path, allow_pickle=False) as data:
        for role in OFFICIAL_ROLES:
            for suffix in ("images", "labels", "sites", "slides"):
                key = f"{role}_{suffix}"
                if key not in data:
                    raise ValueError(f"missing required array '{key}' in {path}")
            imgs = _to_grayscale_28(data[f"{role}_images"])
            lbls = np.asarray(data[f"{role}_labels"], dtype=int).ravel()
            sites = np.asarray(data[f"{role}_sites"], dtype=int).ravel()
            slides = np.asarray(data[f"{role}_slides"], dtype=int).ravel()
            ids = tuple(f"{role}-s{int(s)}-sl{int(sl)}-{i:04d}" for i, (s, sl) in enumerate(zip(sites, slides)))
            splits[role] = SiteSplit(imgs, lbls, sites, slides, ids)
    validate_site_splits(splits)
    return splits, digest


def _make_patch(rng: np.random.Generator, label: int, site: int) -> np.ndarray:
    """Generate a deterministic 28x28 synthetic histopathology-style patch with hospital stain/contrast shift."""
    # Hospital-specific background brightness, contrast scale, and nuisance border artifact.
    site_params = {
        0: (0.22, 0.85, 0.08, 0.70),   # majority clean hospital, strong nuisance cue
        3: (0.30, 0.75, 0.10, 0.65),   # moderate hospital
        4: (0.42, 0.55, 0.15, -0.35),  # minority hard training hospital with reversed nuisance
        1: (0.36, 0.60, 0.13, -0.25),  # OOD validation hospital (site 1)
        2: (0.46, 0.48, 0.16, -0.45),  # OOD test hospital (site 2)
    }
    bg, contrast, noise_sd, nuisance_corr = site_params[site]
    img = rng.normal(bg, noise_sd, size=(28, 28))
    yy, xx = np.mgrid[0:28, 0:28]
    # True morphological signal: central nuclear cluster (present when label == 1).
    cy = 14 + rng.integers(-3, 4)
    cx = 14 + rng.integers(-3, 4)
    radius2 = (yy - cy) ** 2 + (xx - cx) ** 2
    if label == 1:
        img += contrast * 0.55 * np.exp(-radius2 / 14.0)
        # Secondary high-frequency mitotic texture.
        img[cy - 2:cy + 3, cx - 2:cx + 3] += contrast * 0.20 * ((yy[cy - 2:cy + 3, cx - 2:cx + 3] + xx[cy - 2:cy + 3, cx - 2:cx + 3]) % 2)
    else:
        img += contrast * 0.18 * np.exp(-radius2 / 24.0)
    # Site-correlated stain corner nuisance (exploited by ERM on majority hospitals 0 & 3).
    nuisance_on = (rng.random() < (0.5 + 0.45 * nuisance_corr)) if label == 1 else (rng.random() < (0.5 - 0.45 * nuisance_corr))
    if nuisance_on:
        img[1:6, 1:6] += 0.35
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def synthetic_site_splits(seed: int = 41) -> dict[str, SiteSplit]:
    """Generate a deterministic 5-hospital synthetic Camelyon17-like benchmark with disjoint slides."""
    rng = np.random.default_rng(seed)

    def build_split(role: str, site_slide_specs: list[tuple[int, list[int], int]]) -> SiteSplit:
        imgs, lbls, sites, slides, ids = [], [], [], [], []
        idx = 0
        for site, slide_ids, per_slide in site_slide_specs:
            for sl in slide_ids:
                for k in range(per_slide):
                    label = k % 2
                    imgs.append(_make_patch(rng, label, site))
                    lbls.append(label)
                    sites.append(site)
                    slides.append(sl)
                    ids.append(f"{role}-s{site}-sl{sl}-{idx:04d}")
                    idx += 1
        return SiteSplit(
            np.stack(imgs, axis=0),
            np.asarray(lbls, dtype=int),
            np.asarray(sites, dtype=int),
            np.asarray(slides, dtype=int),
            tuple(ids),
        )

    # Imbalanced training hospitals (sites 0 and 3 dominate; site 4 is minority hard site).
    splits = {
        "train": build_split("train", [
            (0, [101, 102, 103, 104], 18),
            (3, [301, 302, 303], 16),
            (4, [401, 402], 12),
        ]),
        "id_val": build_split("id_val", [
            (0, [105, 106], 12),
            (3, [304, 305], 12),
            (4, [403, 404], 12),
        ]),
        "ood_val": build_split("ood_val", [
            (1, [201, 202, 203, 204], 16),
        ]),
        "ood_test": build_split("ood_test", [
            (2, [501, 502, 503, 504, 505, 506], 16),
        ]),
    }
    validate_site_splits(splits)
    return splits


def fit_group_dro(
    x: np.ndarray,
    y: np.ndarray,
    sites: np.ndarray,
    *,
    seed: int = 41,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 0.035,
    dro_step_size: float = 0.15,
) -> tuple[TinyCNN, dict[int, float]]:
    """Train TinyCNN with exponentiated-gradient Group DRO (Sagawa et al., 2020) across hospital sites."""
    unique_sites = sorted(int(s) for s in np.unique(sites))
    if len(unique_sites) < 2:
        raise ValueError("Group DRO requires at least 2 training sites")
    model = TinyCNN.initialize(seed)
    rng = np.random.default_rng(seed)
    params = [model.kernel, model.bias, model.head, model.intercept]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    q = np.full(len(unique_sites), 1.0 / len(unique_sites), dtype=float)
    step = 0

    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            idx = order[start:start + batch_size]
            bx, by, bs = x[idx], y[idx], sites[idx]
            # Compute per-site average loss in this mini-batch and update group weights q.
            group_losses = np.zeros(len(unique_sites), dtype=float)
            present = np.zeros(len(unique_sites), dtype=bool)
            logits = model.logits(bx)
            per_sample = np.logaddexp(0.0, logits) - by.astype(float) * logits
            for gi, site_id in enumerate(unique_sites):
                mask = bs == site_id
                if np.any(mask):
                    group_losses[gi] = float(np.mean(per_sample[mask]))
                    present[gi] = True
            if np.any(present):
                q = q * np.exp(dro_step_size * group_losses)
                q = q / q.sum()

            # Build sample weights so each present site contributes proportionally to q[gi].
            sample_w = np.zeros(len(idx), dtype=float)
            for gi, site_id in enumerate(unique_sites):
                mask = bs == site_id
                count = int(np.sum(mask))
                if count > 0:
                    sample_w[mask] = q[gi] / count
            if sample_w.sum() <= 0:
                continue
            _, grad = model.loss_gradients(bx, by, sample_weights=sample_w)
            step += 1
            for i, (p, g) in enumerate(zip(params, grad)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p -= lr * (m[i] / (1.0 - 0.9 ** step)) / (np.sqrt(v[i] / (1.0 - 0.999 ** step)) + 1e-8)

    final_q = {site_id: float(q[gi]) for gi, site_id in enumerate(unique_sites)}
    return model, final_q


def slide_grouped_bootstrap_brier_delta(
    y: np.ndarray,
    slides: np.ndarray,
    baseline_p: np.ndarray,
    variant_p: np.ndarray,
    *,
    seed: int = 41,
    repeats: int = 250,
) -> tuple[float, float, float]:
    """Paired slide-cluster bootstrap of (variant_brier - baseline_brier)."""
    per_patch = (variant_p - y) ** 2 - (baseline_p - y) ** 2
    unique_slides = np.unique(slides)
    slide_indices = [np.flatnonzero(slides == sl) for sl in unique_slides]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        sampled = rng.integers(0, len(slide_indices), size=len(slide_indices))
        idx = np.concatenate([slide_indices[i] for i in sampled])
        draws.append(float(np.mean(per_patch[idx])))
    return float(np.mean(per_patch)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _worst_site_metrics(y: np.ndarray, p: np.ndarray, sites: np.ndarray) -> tuple[float, float]:
    worst_brier = 0.0
    worst_err = 0.0
    for s in np.unique(sites):
        m = sites == s
        b = float(np.mean((p[m] - y[m]) ** 2))
        e = float(np.mean((p[m] >= 0.5) != y[m]))
        worst_brier = max(worst_brier, b)
        worst_err = max(worst_err, e)
    return worst_brier, worst_err


def run_site_shift(
    output: Path,
    path: Path | None = None,
    sha256: str | None = None,
    terms_confirmed: bool = False,
    seed: int = 41,
    *,
    data_seed: int | None = None,
    epochs: int = 12,
    dro_step_size: float = 0.15,
) -> list[dict]:
    """Run R04 multi-site shift evaluation comparing ERM vs. Group DRO on fixed ID/OOD hospital splits."""
    start = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if path is not None:
        splits, digest = load_site_npz(path, sha256 or "", terms_confirmed=terms_confirmed)
        source = "local_site_npz"
    else:
        splits, digest = synthetic_site_splits(data_seed), None
        source = "synthetic_camelyon17_pilot"

    train, id_val = splits["train"], splits["id_val"]
    erm_model = TinyCNN.initialize(seed).fit(train.images, train.labels, seed=seed, epochs=epochs)
    dro_model, final_dro_weights = fit_group_dro(
        train.images, train.labels, train.sites,
        seed=seed, epochs=epochs, dro_step_size=dro_step_size,
    )

    models = {"erm": erm_model, "group_dro": dro_model}
    calibrators: dict[str, TemperatureScaler] = {}
    thresholds: dict[tuple[str, str], float] = {}
    for algo, model in models.items():
        val_logits = model.logits(id_val.images)
        scaler = TemperatureScaler.fit(val_logits, id_val.labels)
        calibrators[algo] = scaler
        for cal_mode, probs in [("raw", expit(val_logits)), ("calibrated", scaler.predict(val_logits))]:
            thresholds[(algo, cal_mode)] = float(np.quantile(np.maximum(probs, 1.0 - probs), 0.2))

    config = {
        "experiment": "r04_multi_site_shift",
        "source": source,
        "data_sha256": digest,
        "seed": seed,
        "data_seed": data_seed,
        "epochs": epochs,
        "dro_step_size": dro_step_size,
        "final_dro_site_weights": {str(k): v for k, v in final_dro_weights.items()},
        "algorithms": ["erm", "group_dro"],
        "split_sizes": {role: int(len(sp.labels)) for role, sp in splits.items()},
        "split_sites": {role: sorted(int(s) for s in np.unique(sp.sites)) for role, sp in splits.items()},
        "split_slide_counts": {role: int(len(np.unique(sp.slides))) for role, sp in splits.items()},
        "model_parameter_sha256": {
            algo: stable_hash({k: array_hash(getattr(m, k)) for k in ("kernel", "bias", "head", "intercept")})
            for algo, m in models.items()
        },
        "patch_level_only": True,
    }
    hashes = {}
    for role, sp in splits.items():
        hashes[f"{role}-images"] = array_hash(sp.images)
        hashes[f"{role}-labels"] = array_hash(sp.labels)
        hashes[f"{role}-sites"] = array_hash(sp.sites)
        hashes[f"{role}-slides"] = array_hash(sp.slides)

    # Precompute ERM probabilities per (eval_split, cal_mode) for slide-grouped paired deltas.
    eval_roles = ("id_val", "ood_val", "ood_test")
    erm_probs: dict[tuple[str, str], np.ndarray] = {}
    for role in eval_roles:
        sp = splits[role]
        logits = erm_model.logits(sp.images)
        erm_probs[(role, "raw")] = expit(logits)
        erm_probs[(role, "calibrated")] = calibrators["erm"].predict(logits)

    rows, cases = [], []
    for role in eval_roles:
        sp = splits[role]
        for algo, model in models.items():
            logits = model.logits(sp.images)
            for cal_mode, probs in [("raw", expit(logits)), ("calibrated", calibrators[algo].predict(logits))]:
                curve = risk_coverage(sp.labels, probs)
                worst_brier, worst_err = _worst_site_metrics(sp.labels, probs, sp.sites)
                if algo == "erm":
                    delta_brier, ci_lo, ci_hi = 0.0, 0.0, 0.0
                else:
                    delta_brier, ci_lo, ci_hi = slide_grouped_bootstrap_brier_delta(
                        sp.labels, sp.slides, erm_probs[(role, cal_mode)], probs, seed=seed
                    )
                common = {"condition": role, "algorithm": algo, "method": f"{algo}_{cal_mode}"}
                rows.append({
                    **common,
                    "calibration": cal_mode,
                    "n_slides": int(len(np.unique(sp.slides))),
                    **binary_metrics(sp.labels, probs),
                    **selective_metrics(sp.labels, probs, thresholds[(algo, cal_mode)]),
                    "confidence_threshold": thresholds[(algo, cal_mode)],
                    "aurc": aurc(curve),
                    "worst_site_brier": worst_brier,
                    "worst_site_error": worst_err,
                    "slide_bootstrap_delta_brier_vs_erm": delta_brier,
                    "slide_bootstrap_ci_low": ci_lo,
                    "slide_bootstrap_ci_high": ci_hi,
                })
                cases.extend({
                    **common,
                    "case": cid,
                    "site": int(site),
                    "slide": int(slide),
                    "label": int(y),
                    "probability": float(pr),
                    "correct": bool((pr >= 0.5) == bool(y)),
                } for cid, site, slide, y, pr in zip(sp.ids, sp.sites, sp.slides, sp.labels, probs))

    limitations = [
        "Patch-level evaluation only; whole-slide diagnosis or clinical staging is not modeled.",
        "Temperature scaling and confidence thresholds are fit strictly on id_val with no cross-site test adaptation.",
        "TinyCNN CPU baseline with limited capacity; not a clinical histopathology foundation model.",
        "No clinical validation or deployment readiness claim.",
    ]
    if path is None:
        limitations.append("Synthetic 5-hospital site-shift fixture; official WILDS Camelyon17 archive not accessed.")
    write_run(output, config, rows, cases, hashes, perf_counter() - start, limitations, synthetic=(path is None))
    return rows
