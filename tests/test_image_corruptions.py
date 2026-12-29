import unittest

import numpy as np

from medical_reliability.image_experiment import corrupt, paired_brier_delta


class ImageCorruptionTests(unittest.TestCase):
    def test_corruption_reproducibility_and_range(self):
        x = np.zeros((2, 28, 28), np.float32)
        x[:, 10:15, 10:15] = 1
        for kind in ("noise", "blur", "contrast"):
            y = corrupt(x, kind, 3, 4)
            np.testing.assert_array_equal(y, corrupt(x, kind, 3, 4))
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(np.all((y >= 0) & (y <= 1)))
            self.assertFalse(np.array_equal(x, y))

    def test_paired_brier_delta(self):
        y = np.array([0., 1.])
        clean, shift = y.copy(), 1 - y
        np.testing.assert_allclose(paired_brier_delta(y, clean, shift), [1., 1., 1.])
