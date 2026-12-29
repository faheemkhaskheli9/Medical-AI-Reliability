import unittest

import numpy as np
from scipy.special import expit

from medical_reliability.calibration import TemperatureScaler
from medical_reliability.metrics import aurc, binary_metrics, calibration_bins, risk_coverage, selective_metrics
from medical_reliability.shifts import generate, null_shift, prior_shift, verify_disjoint


class ReliabilityTests(unittest.TestCase):
    def test_known_metrics(self):
        m = binary_metrics([0, 0, 1, 1], [.1, .2, .8, .9])
        self.assertAlmostEqual(m["brier"], .025)
        self.assertAlmostEqual(m["auroc"], 1)
        self.assertEqual((m["tp"], m["tn"], m["fp"], m["fn"]), (2, 2, 0, 0))
        self.assertIsNone(binary_metrics([0, 0], [.2, .3])["auroc"])
        self.assertEqual(calibration_bins([0, 1], [0, 1], 2)[1]["n"], 1)

    def test_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [-1, 1])
        with self.assertRaises(ValueError):
            binary_metrics([], [])

    def test_selection_ties_and_abstention(self):
        y, p = [0, 1, 0], [.1, .9, .6]
        curve = risk_coverage(y, p)
        self.assertEqual(curve[0]["accepted_n"], 2)
        self.assertAlmostEqual(aurc(curve), 1 / 9)
        self.assertIsNone(selective_metrics(y, p, 1)["accepted_error"])
        self.assertAlmostEqual(selective_metrics(y, p, .9)["coverage"], 2 / 3)

    def test_temperature_improves_known_overconfidence_fixture(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
        z = np.array([4, 4, 4, 4, -4, -4, -4, -4])
        scaler = TemperatureScaler.fit(z, y)
        self.assertGreater(scaler.temperature, 1)
        self.assertLess(binary_metrics(y, scaler.predict(z))["nll"],
                        binary_metrics(y, expit(z))["nll"])

    def test_shift_controls(self):
        clean = generate(100, 8, "clean")
        changed = null_shift(clean)
        np.testing.assert_array_equal(clean.x[:, :2], changed.x[:, :2])
        np.testing.assert_array_equal(clean.y, changed.y)
        self.assertFalse(np.array_equal(clean.x, changed.x))
        self.assertAlmostEqual(prior_shift(100, 17, .7).y.mean(), .7)
        with self.assertRaises(ValueError):
            verify_disjoint(clean, changed)
        verify_disjoint(clean, generate(100, 9, "val"))
