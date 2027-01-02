"""Temperature scaling using only explicitly designated validation logits."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


@dataclass(frozen=True)
class TemperatureScaler:
    temperature: float

    @classmethod
    def fit(cls, validation_logits, validation_labels):
        z, y = np.asarray(validation_logits, float), np.asarray(validation_labels)
        if z.ndim != 1 or y.shape != z.shape or not len(z) or not np.isfinite(z).all():
            raise ValueError("finite matching validation vectors required")
        if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
            raise ValueError("validation requires both binary classes")
        def objective(log_t):
            s = z / np.exp(log_t)
            return float(np.mean(np.logaddexp(0, s) - y * s))
        result = minimize_scalar(objective, bounds=(-3, 3), method="bounded")
        if not result.success or not np.isfinite(result.fun):
            raise ValueError("calibration optimization failed")
        return cls(float(np.exp(result.x)))

    def predict(self, logits):
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        z = np.asarray(logits, float)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite logits")
        return expit(z / self.temperature)


@dataclass(frozen=True)
class PlattScaler:
    """Validation-only affine logit recalibration (slope * z + intercept)."""
    slope: float
    intercept: float

    @classmethod
    def fit(cls, validation_logits, validation_labels, *, l2: float = 1e-4):
        from scipy.optimize import minimize

        z, y = np.asarray(validation_logits, float), np.asarray(validation_labels)
        if z.ndim != 1 or y.shape != z.shape or not len(z) or not np.isfinite(z).all():
            raise ValueError("finite matching validation vectors required")
        if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
            raise ValueError("validation requires both binary classes")

        def objective(params):
            a, b = params
            s = np.clip(a * z + b, -40.0, 40.0)
            nll = float(np.mean(np.logaddexp(0.0, s) - y * s))
            return nll + l2 * ((a - 1.0) ** 2 + b * b)

        res = minimize(objective, np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(1e-3, 10.0), (-10.0, 10.0)])
        if not res.success or not np.isfinite(res.fun):
            raise ValueError("Platt calibration optimization failed")
        return cls(float(res.x[0]), float(res.x[1]))

    def predict(self, logits):
        z = np.asarray(logits, float)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite logits")
        return expit(self.slope * z + self.intercept)


class IsotonicCalibrator:
    """Validation-only monotone isotonic regression calibrator."""

    def __init__(self, model):
        self._model = model

    @classmethod
    def fit(cls, validation_logits, validation_labels):
        from sklearn.isotonic import IsotonicRegression

        z, y = np.asarray(validation_logits, float), np.asarray(validation_labels)
        if z.ndim != 1 or y.shape != z.shape or not len(z) or not np.isfinite(z).all():
            raise ValueError("finite matching validation vectors required")
        if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
            raise ValueError("validation requires both binary classes")
        iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        iso.fit(expit(z), y.astype(float))
        return cls(iso)

    def predict(self, logits):
        z = np.asarray(logits, float)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite logits")
        return np.asarray(self._model.predict(expit(z)), dtype=float)

