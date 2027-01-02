import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_reliability.calibration import IsotonicCalibrator, PlattScaler
from medical_reliability.cli import main
from medical_reliability.ood import (
    MahalanobisDetector,
    detection_metrics,
    symmetric_binary_energy,
)


class OODAndCalibrationTests(unittest.TestCase):
    def test_platt_and_isotonic_improve_biased_logits(self):
        rng = np.random.default_rng(7)
        z = rng.normal(0.0, 2.0, size=200)
        y = (rng.random(200) < (1.0 / (1.0 + np.exp(-(z - 1.5))))).astype(int)
        # Raw logits are shifted by +1.5 relative to true log-odds
        platt = PlattScaler.fit(z, y)
        iso = IsotonicCalibrator.fit(z, y)
        raw_brier = float(np.mean((1.0 / (1.0 + np.exp(-z)) - y) ** 2))
        platt_brier = float(np.mean((platt.predict(z) - y) ** 2))
        iso_brier = float(np.mean((iso.predict(z) - y) ** 2))
        self.assertLess(platt_brier, raw_brier)
        self.assertLess(iso_brier, raw_brier)

    def test_energy_mahalanobis_and_fpr95_orientation(self):
        # Symmetric binary energy is highest at z=0 and lower for confident +/- logits
        e = symmetric_binary_energy([-5.0, 0.0, 5.0])
        self.assertGreater(e[1], e[0])
        self.assertAlmostEqual(e[0], e[2], places=9)

        rng = np.random.default_rng(11)
        h0 = rng.normal(-2.0, 0.3, size=(50, 4))
        h1 = rng.normal(2.0, 0.3, size=(50, 4))
        det = MahalanobisDetector.fit(np.vstack([h0, h1]), np.array([0] * 50 + [1] * 50))
        id_s = det.score(np.vstack([h0[:10], h1[:10]]))
        ood_s = det.score(np.full((20, 4), 10.0))
        m = detection_metrics([0] * 20 + [1] * 20, np.concatenate([id_s, ood_s]))
        self.assertAlmostEqual(m["auroc"], 1.0, places=9)
        self.assertAlmostEqual(m["fpr_at_95_tpr"], 0.0, places=9)

        # Single-class input returns explicit undefined status
        single = detection_metrics([0, 0, 0], [0.1, 0.2, 0.3])
        self.assertEqual(single["status"], "single_class_undefined")
        self.assertIsNone(single["auroc"])

    def test_ood_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ood"
            main(["run", "ood", "--output", str(out)])
            meta = json.loads((out / "run.json").read_text())
            self.assertEqual(meta["config"]["experiment"], "r06_ood_vs_error_detection")
            self.assertFalse(meta["clinical_validation"])
            self.assertTrue((out / "metrics.csv").exists())
            self.assertTrue((out / "calibration_comparison.csv").exists())


if __name__ == "__main__":
    unittest.main()
