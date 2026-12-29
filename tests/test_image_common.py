import tempfile
import unittest
from pathlib import Path

import numpy as np

from medical_reliability.image_data import file_hash, generate_images, load_binary_npz, toy_splits
from medical_reliability.image_model import TinyCNN


class ImageModelTests(unittest.TestCase):
    def test_gradient_finite_difference(self):
        model = TinyCNN.initialize(7, filters=2)
        rng = np.random.default_rng(8)
        x, y = rng.uniform(.1, .9, (3, 6, 6)), np.array([0, 1, 0])
        _, grads = model.loss_gradients(x, y)
        eps = 1e-5
        old = model.kernel[0, 1, 1]
        model.kernel[0, 1, 1] = old + eps
        plus = model.loss_gradients(x, y)[0]
        model.kernel[0, 1, 1] = old - eps
        minus = model.loss_gradients(x, y)[0]
        model.kernel[0, 1, 1] = old
        self.assertAlmostEqual(grads[0][0, 1, 1], (plus - minus) / (2 * eps), places=6)
        inp = model.input_gradient(x)[0, 2, 3]
        a, b = x.copy(), x.copy()
        a[0, 2, 3] += eps
        b[0, 2, 3] -= eps
        self.assertAlmostEqual(inp, (model.logits(a)[0] - model.logits(b)[0]) / (2 * eps), places=6)

    def test_training_checkpoint(self):
        split = generate_images(40, 11, "train")
        m = TinyCNN.initialize(11)
        loss = m.loss_gradients(split.images, split.labels)[0]
        m.fit(split.images, split.labels, seed=11, epochs=5, batch_size=8)
        self.assertLess(m.loss_gradients(split.images, split.labels)[0], loss)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.npz"
            m.save(p)
            np.testing.assert_allclose(m.predict(split.images), TinyCNN.load(p).predict(split.images))

    def test_local_npz_contract_and_duplicate_detection(self):
        toy = toy_splits(7)
        arrays = {}
        for role, split in toy.items():
            arrays[role + "_images"] = (split.images[:6] * 255).astype(np.uint8)
            arrays[role + "_labels"] = split.labels[:6, None]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "binary.npz"
            np.savez(path, **arrays)
            with self.assertRaises(ValueError):
                load_binary_npz(path, file_hash(path))
            split, _ = load_binary_npz(path, file_hash(path), terms_confirmed=True)
            self.assertEqual(split["test"].images.shape, (6, 28, 28))
            with self.assertRaises(ValueError):
                load_binary_npz(path, "invalid", terms_confirmed=True)
            arrays["test_images"][0] = arrays["train_images"][0]
            np.savez(path, **arrays)
            with self.assertRaises(ValueError):
                load_binary_npz(path, file_hash(path), terms_confirmed=True)
