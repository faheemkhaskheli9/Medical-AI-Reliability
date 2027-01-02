"""REL-015/016: time-window drift monitoring simulator with delayed labels (R07).

Monitor thresholds are calibrated strictly on clean development windows and never tuned
on held-out replay streams. Compares input-feature KS drift, unlabeled output-score KS
drift, and delayed-label Brier monitoring across no-shift, benign output-null shift,
abrupt covariate shift, and gradual/abrupt conditional shift scenarios.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

from .calibration import TemperatureScaler
from .reporting import array_hash, write_run
from .shifts import Cohort, generate, null_shift


@dataclass(frozen=True)
class ReplayWindow:
    window: int
    cohort: Cohort
    true_shifted: bool
    harmful_shift: bool


def simulate_stream(
    scenario: str,
    *,
    n_windows: int = 20,
    window_size: int = 120,
    shift_start: int = 8,
    seed: int = 100,
) -> list[ReplayWindow]:
    """Generate an ordered synthetic replay stream with known shift onset and harm status."""
    if n_windows < 4 or window_size < 10 or not 1 <= shift_start < n_windows:
        raise ValueError("invalid stream parameters")
    windows: list[ReplayWindow] = []
    for t in range(n_windows):
        w_seed = seed + t * 17
        role = f"{scenario}-w{t:02d}"
        if scenario == "no_shift" or t < shift_start:
            c = generate(window_size, w_seed, role)
            windows.append(ReplayWindow(t, c, False, False))
        elif scenario == "benign_output_null":
            c = null_shift(generate(window_size, w_seed, role), offset=3.0)
            windows.append(ReplayWindow(t, c, True, False))
        elif scenario == "abrupt_covariate":
            c = generate(window_size, w_seed, role, covariate=2.0)
            windows.append(ReplayWindow(t, c, True, True))
        elif scenario == "abrupt_conditional":
            c = generate(window_size, w_seed, role, conditional=3.6)
            windows.append(ReplayWindow(t, c, True, True))
        elif scenario == "gradual_conditional":
            ramp = min(1.0, (t - shift_start + 1) / max(1, (n_windows - shift_start) // 2))
            c = generate(window_size, w_seed, role, conditional=3.6 * ramp)
            windows.append(ReplayWindow(t, c, True, True))
        else:
            raise ValueError(f"unknown monitoring scenario: {scenario}")
    return windows


def _max_feature_ks(ref_x: np.ndarray, cur_x: np.ndarray) -> float:
    return float(max(ks_2samp(ref_x[:, j], cur_x[:, j]).statistic for j in range(ref_x.shape[1])))


def _score_ks(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    return float(ks_2samp(ref_p, cur_p).statistic)


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _max_confidence(p: np.ndarray) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    return np.maximum(arr, 1.0 - arr)


@dataclass(frozen=True)
class ATCEstimator:
    """Average Thresholded Confidence (Garg et al., ICLR 2022) fit on clean validation."""
    threshold: float

    @classmethod
    def fit(cls, val_probs: np.ndarray, val_labels: np.ndarray) -> "ATCEstimator":
        p = np.asarray(val_probs, dtype=float)
        y = np.asarray(val_labels, dtype=int)
        if p.ndim != 1 or p.shape != y.shape or not len(p):
            raise ValueError("matching non-empty validation probabilities and labels required")
        conf = _max_confidence(p)
        val_err = float(np.mean((p >= 0.5) != y))
        t = float(np.quantile(conf, np.clip(val_err, 0.0, 1.0)))
        return cls(threshold=t)

    def estimate_error(self, probs: np.ndarray) -> float:
        conf = _max_confidence(probs)
        return float(np.mean(conf < self.threshold))


@dataclass(frozen=True)
class DoCEstimator:
    """Difference of Confidences (Guillory et al., ICCV 2021) fit on clean validation."""
    val_error: float
    val_mean_confidence: float

    @classmethod
    def fit(cls, val_probs: np.ndarray, val_labels: np.ndarray) -> "DoCEstimator":
        p = np.asarray(val_probs, dtype=float)
        y = np.asarray(val_labels, dtype=int)
        if p.ndim != 1 or p.shape != y.shape or not len(p):
            raise ValueError("matching non-empty validation probabilities and labels required")
        val_err = float(np.mean((p >= 0.5) != y))
        val_conf = float(np.mean(_max_confidence(p)))
        return cls(val_error=val_err, val_mean_confidence=val_conf)

    def estimate_error(self, probs: np.ndarray) -> float:
        target_conf = float(np.mean(_max_confidence(probs)))
        return float(np.clip(self.val_error + (self.val_mean_confidence - target_conf), 0.0, 1.0))


def calibrate_monitors(
    ref_x: np.ndarray,
    ref_p: np.ndarray,
    dev_windows: list[Cohort],
    predict_fn,
    *,
    quantile: float = 0.95,
    atc: ATCEstimator | None = None,
    doc: DoCEstimator | None = None,
) -> dict[str, float]:
    """Fit monitor alert thresholds strictly on clean development windows."""
    if len(dev_windows) < 5 or not 0 < quantile <= 1:
        raise ValueError("need at least 5 clean development windows and quantile in (0, 1]")
    input_scores, output_scores, brier_scores = [], [], []
    atc_scores, doc_scores = [], []
    for w in dev_windows:
        p = predict_fn(w.x)
        input_scores.append(_max_feature_ks(ref_x, w.x))
        output_scores.append(_score_ks(ref_p, p))
        brier_scores.append(_brier(w.y, p))
        if atc is not None:
            atc_scores.append(atc.estimate_error(p))
        if doc is not None:
            doc_scores.append(doc.estimate_error(p))
    thresholds = {
        "input_ks": float(np.quantile(input_scores, quantile)),
        "score_ks": float(np.quantile(output_scores, quantile)),
        "delayed_brier": float(np.quantile(brier_scores, quantile)),
    }
    if atc is not None:
        thresholds["atc_error"] = float(np.quantile(atc_scores, quantile))
    if doc is not None:
        thresholds["doc_error"] = float(np.quantile(doc_scores, quantile))
    return thresholds


def run_monitoring(
    output,
    *,
    seed: int = 19,
    n_dev_windows: int = 20,
    n_windows: int = 20,
    window_size: int = 120,
    shift_start: int = 8,
    label_delay: int = 3,
    threshold_quantile: float = 0.95,
):
    if label_delay < 0 or label_delay >= n_windows:
        raise ValueError("label_delay must be in [0, n_windows)")
    t0 = perf_counter()

    train = generate(800, seed, "train")
    val = generate(300, seed + 1, "val")
    model = LogisticRegression(random_state=seed).fit(train.x[:, :2], train.y)

    def raw_logits(x):
        return model.decision_function(x[:, :2]) * 1.8

    scaler = TemperatureScaler.fit(raw_logits(val.x), val.y)

    def predict_fn(x):
        return scaler.predict(raw_logits(x))

    ref_p = predict_fn(val.x)
    atc = ATCEstimator.fit(ref_p, val.y)
    doc = DoCEstimator.fit(ref_p, val.y)
    dev_windows = [
        generate(window_size, seed + 50 + i, f"dev-w{i:02d}") for i in range(n_dev_windows)
    ]
    thresholds = calibrate_monitors(
        val.x, ref_p, dev_windows, predict_fn, quantile=threshold_quantile, atc=atc, doc=doc
    )

    scenarios = (
        "no_shift",
        "benign_output_null",
        "abrupt_covariate",
        "gradual_conditional",
        "abrupt_conditional",
    )
    hashes = {
        "train": array_hash(np.column_stack([train.x, train.y])),
        "val": array_hash(np.column_stack([val.x, val.y])),
    }
    rows, cases = [], []

    for s_idx, scenario in enumerate(scenarios):
        stream = simulate_stream(
            scenario,
            n_windows=n_windows,
            window_size=window_size,
            shift_start=shift_start,
            seed=seed + 1000 * (s_idx + 1),
        )
        probs_by_t = [predict_fn(w.cohort.x) for w in stream]
        briers_by_t = [_brier(w.cohort.y, probs_by_t[t]) for t, w in enumerate(stream)]
        errors_by_t = [
            float(np.mean((probs_by_t[t] >= 0.5) != w.cohort.y)) for t, w in enumerate(stream)
        ]

        for monitor in ("input_ks", "score_ks", "atc_error", "doc_error", "delayed_brier"):
            thresh = thresholds[monitor]
            alerts = []
            est_abs_errors = []
            for t, w in enumerate(stream):
                if monitor == "input_ks":
                    score = _max_feature_ks(val.x, w.cohort.x)
                    labels_used = False
                    alert = score > thresh
                elif monitor == "score_ks":
                    score = _score_ks(ref_p, probs_by_t[t])
                    labels_used = False
                    alert = score > thresh
                elif monitor == "atc_error":
                    score = atc.estimate_error(probs_by_t[t])
                    labels_used = False
                    alert = score > thresh
                    est_abs_errors.append(abs(score - errors_by_t[t]))
                elif monitor == "doc_error":
                    score = doc.estimate_error(probs_by_t[t])
                    labels_used = False
                    alert = score > thresh
                    est_abs_errors.append(abs(score - errors_by_t[t]))
                else:
                    obs_t = t - label_delay
                    if obs_t < 0:
                        score = None
                        labels_used = False
                        alert = False
                    else:
                        score = briers_by_t[obs_t]
                        labels_used = True
                        alert = score > thresh
                alerts.append(alert)
                cases.append({
                    "scenario": scenario,
                    "monitor": monitor,
                    "window": t,
                    "true_shifted": w.true_shifted,
                    "harmful_shift": w.harmful_shift,
                    "true_window_brier": briers_by_t[t],
                    "true_window_error": errors_by_t[t],
                    "monitor_score": score,
                    "threshold": thresh,
                    "alert": alert,
                    "labels_available": labels_used,
                    "label_delay": label_delay if monitor == "delayed_brier" else 0,
                })

            non_harmful_obs = []
            true_det_t = None
            for t, alert in enumerate(alerts):
                obs_t = (t - label_delay) if monitor == "delayed_brier" else t
                if obs_t < 0:
                    continue
                if stream[obs_t].harmful_shift:
                    if alert and true_det_t is None:
                        true_det_t = t
                else:
                    non_harmful_obs.append(alert)

            harmful_idx = [t for t, w in enumerate(stream) if w.harmful_shift]
            false_alarm_rate = (
                sum(non_harmful_obs) / len(non_harmful_obs) if non_harmful_obs else 0.0
            )
            alert_burden = sum(alerts) / len(stream)

            detected = true_det_t is not None
            delay = (true_det_t - shift_start) if detected else None

            # Count harmful windows whose true Brier exceeded the clean dev ceiling before detection
            brier_ceiling = thresholds["delayed_brier"]
            harmful_high_brier = [t for t in harmful_idx if briers_by_t[t] > brier_ceiling]
            if detected:
                missed_harm = sum(1 for t in harmful_high_brier if t < true_det_t)
            else:
                missed_harm = len(harmful_high_brier)

            rows.append({
                "scenario": scenario,
                "monitor": monitor,
                "n_windows": n_windows,
                "shift_start": None if scenario == "no_shift" else shift_start,
                "has_harmful_shift": bool(harmful_idx),
                "label_delay": label_delay if monitor == "delayed_brier" else 0,
                "threshold": thresh,
                "false_alarm_rate": float(false_alarm_rate),
                "alert_burden": float(alert_burden),
                "detected": detected,
                "detection_delay": delay,
                "harmful_high_brier_windows": len(harmful_high_brier),
                "missed_harmful_windows": missed_harm,
                "est_error_mae": float(np.mean(est_abs_errors)) if est_abs_errors else None,
            })

    config = {
        "experiment": "r07_drift_monitoring_replay",
        "seed": seed,
        "n_dev_windows": n_dev_windows,
        "n_windows": n_windows,
        "window_size": window_size,
        "shift_start": shift_start,
        "label_delay": label_delay,
        "threshold_quantile": threshold_quantile,
        "monitor_thresholds": thresholds,
        "atc_threshold": atc.threshold,
        "doc_val_error": doc.val_error,
        "doc_val_mean_confidence": doc.val_mean_confidence,
    }
    limitations = [
        "Synthetic time-window replay with known shift timestamps; not clinical deployment logs.",
        "Monitor thresholds are calibrated strictly on clean development windows, never tuned on replay.",
        "Input KS drift and label-free estimators (ATC, DoC) cannot reliably detect pure conditional P(Y|X) shifts.",
        "Delayed-label monitoring incurs detection delay equal to at least label_delay windows.",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
