"""Tiny trainable convolutional model, using NumPy with explicit derivatives."""
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit


@dataclass
class TinyCNN:
    kernel: np.ndarray
    bias: np.ndarray
    head: np.ndarray
    intercept: np.ndarray

    @classmethod
    def initialize(cls, seed=41, filters=6):
        rng = np.random.default_rng(seed)
        return cls(rng.normal(0, .25, (filters, 3, 3)), np.full(filters, .02),
                   rng.normal(0, .4, filters), np.zeros(1))

    def _forward(self, images):
        x = np.asarray(images, dtype=float)
        if x.ndim != 3 or min(x.shape[1:]) < 3 or not np.isfinite(x).all():
            raise ValueError("expected finite N,H,W images")
        windows = sliding_window_view(x, (3, 3), axis=(1, 2))
        z = np.einsum("nhwij,fij->nhwf", windows, self.kernel, optimize=True) + self.bias
        features = np.maximum(z, 0.)
        pooled = features.mean(axis=(1, 2))
        logits = pooled @ self.head + self.intercept[0]
        return windows, z, features, pooled, logits

    def pooled_features(self, images, batch_size=64):
        if not len(images):
            raise ValueError("empty image batch")
        return np.concatenate([self._forward(images[i:i+batch_size])[3]
                               for i in range(0, len(images), batch_size)])

    def logits(self, images, batch_size=64):
        if not len(images):
            raise ValueError("empty image batch")
        return np.concatenate([self._forward(images[i:i+batch_size])[-1]
                               for i in range(0, len(images), batch_size)])

    def predict(self, images):
        return expit(self.logits(images))

    def loss_gradients(self, images, labels, sample_weights=None):
        y = np.asarray(labels, float)
        windows, z, _, pooled, logits = self._forward(images)
        if y.shape != logits.shape or not np.isin(y, [0, 1]).all():
            raise ValueError("invalid binary labels")
        per_sample = np.logaddexp(0., logits) - y * logits
        if sample_weights is None:
            w = np.full(len(y), 1.0 / len(y), dtype=float)
        else:
            sw = np.asarray(sample_weights, dtype=float)
            if sw.shape != y.shape or not np.isfinite(sw).all() or np.any(sw < 0) or sw.sum() <= 0:
                raise ValueError("invalid sample weights")
            w = sw / sw.sum()
        loss = float(np.sum(w * per_sample))
        d = (expit(logits) - y) * w
        dz = (d[:, None, None, None] * self.head[None, None, None, :]
              * (z > 0.) / (z.shape[1] * z.shape[2]))
        dk = np.einsum("nhwf,nhwij->fij", dz, windows, optimize=True)
        db = dz.sum(axis=(0, 1, 2))
        return loss, [dk, db, pooled.T @ d, np.array([d.sum()])]

    def fit(self, x, y, *, seed=41, epochs=12, batch_size=32, lr=.035):
        if len(x) < 2 or len(np.unique(y)) != 2 or epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("invalid training configuration")
        rng = np.random.default_rng(seed)
        params = [self.kernel, self.bias, self.head, self.intercept]
        m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                idx = order[start:start + batch_size]
                _, grad = self.loss_gradients(x[idx], y[idx])
                step += 1
                for i, (p, g) in enumerate(zip(params, grad)):
                    m[i] = .9 * m[i] + .1 * g
                    v[i] = .999 * v[i] + .001 * g * g
                    p -= lr * (m[i] / (1 - .9**step)) / (np.sqrt(v[i] / (1 - .999**step)) + 1e-8)
        return self

    def input_gradient(self, images, sign=1.):
        """Derivative of signed target logit with respect to input pixels."""
        x = np.asarray(images, float)
        _, z, _, _, _ = self._forward(x)
        dz = sign * (z > 0.) * self.head / (z.shape[1] * z.shape[2])
        gradient = np.zeros_like(x)
        for i in range(3):
            for j in range(3):
                gradient[:, i:i+z.shape[1], j:j+z.shape[2]] += dz @ self.kernel[:, i, j]
        return gradient

    def gradcam(self, images, sign=1.):
        """Class-specific Grad-CAM of the one convolutional feature map."""
        _, _, activation, _, _ = self._forward(images)
        weights = sign * self.head / (activation.shape[1] * activation.shape[2])
        cam = np.maximum(activation @ weights, 0)
        return np.pad(cam, ((0, 0), (1, 1), (1, 1)))

    def save(self, path):
        np.savez(path, kernel=self.kernel, bias=self.bias, head=self.head, intercept=self.intercept)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            values = [np.asarray(data[k], float) for k in ("kernel", "bias", "head", "intercept")]
        k, b, h, c = values
        if (k.ndim != 3 or k.shape[1:] != (3, 3) or b.shape != (k.shape[0],)
                or h.shape != b.shape or c.shape != (1,)
                or not all(np.isfinite(a).all() for a in values)):
            raise ValueError("invalid tiny CNN checkpoint")
        return cls(*values)
