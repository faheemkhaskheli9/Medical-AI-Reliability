import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_reliability.cli import main
from medical_reliability.recalibration import apply_prior_weights, estimate_bbse_weights, run_recalibration_audit


class RecalibrationAuditTests(unittest.TestCase):
    def test_bbse_recovers_prior_ratio_on_perfect_classifier(self):
        # Source: 50% pos, 50% neg; Target: 80% pos, 20% neg -> true weights [0.4, 1.6]
        val_y = np.array([0] * 50 + [1] * 50)
        val_p = np.where(val_y == 1, 0.9, 0.1)
        tgt_p = np.array([0.1] * 20 + [0.9] * 80)
        w, cond = estimate_bbse_weights(val_p, val_y, tgt_p)
        self.assertAlmostEqual(float(w[0]), 0.4, places=3)
        self.assertAlmostEqual(float(w[1]), 1.6, places=3)
        self.assertTrue(np.isfinite(cond))
        adj = apply_prior_weights(np.array([0.5]), w)
        self.assertAlmostEqual(float(adj[0]), 0.8, places=3)

    def test_run_recalibration_audit_bbse_improves_prior_shift_and_flags_small_n(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "recal"
            rows = run_recalibration_audit(out, seed=37)
            # 4 shifts x 5 methods = 20 rows
            self.assertEqual(len(rows), 20)
            by_key = {(r["shift"], r["method"]): r for r in rows}

            # BBSE should improve Brier under pure prior_shift without using any target labels
            bbse_prior = by_key[("prior_shift", "bbse_prior_adjust")]
            self.assertTrue(bbse_prior["label_free"])
            self.assertEqual(bbse_prior["n_target_labels_used"], 0)
            self.assertLess(bbse_prior["delta_brier_vs_frozen"], -0.02)

            # Small-n slice (n=20 < min_recal_n=30) must be explicitly flagged inconclusive_small_n
            self.assertTrue(by_key[("conditional_shift", "recal_platt_n20")]["inconclusive_small_n"])
            self.assertFalse(by_key[("conditional_shift", "recal_platt_n200")]["inconclusive_small_n"])

            # Large-n labeled recalibration should improve Brier under conditional shift
            self.assertLess(by_key[("conditional_shift", "recal_platt_n200")]["delta_brier_vs_frozen"], 0.0)

            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])
            self.assertEqual(meta["config"]["benchmark"], "recalibration_under_shift")
            self.assertTrue((out / "metrics.csv").exists())
            self.assertTrue((out / "cases.csv").exists())

    def test_cli_recalibrate_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "recal-cli"
            main(["run", "recalibrate", "--output", str(out)])
            self.assertTrue((out / "run.json").exists())
            self.assertTrue((out / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
