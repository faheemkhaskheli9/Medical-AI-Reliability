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
