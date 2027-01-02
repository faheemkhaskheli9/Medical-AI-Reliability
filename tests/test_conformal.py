import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_reliability.cli import main
from medical_reliability.conformal import SplitConformalClassifier, run_conformal


class ConformalPitfallsTests(unittest.TestCase):
    def test_split_conformal_finite_sample_coverage_on_exchangeable_data(self):
        rng = np.random.default_rng(7)
        cal_p = rng.uniform(0.1, 0.9, size=200)
        cal_y = (rng.random(200) < cal_p).astype(int)
        cp = SplitConformalClassifier.fit(cal_p, cal_y, alpha=0.10)

        test_p = rng.uniform(0.1, 0.9, size=400)
        test_y = (rng.random(400) < test_p).astype(int)
        ev = cp.evaluate(test_p, test_y)
        self.assertGreaterEqual(ev["marginal_coverage"], 0.85)
        self.assertAlmostEqual(ev["empty_set_rate"] + ev["singleton_rate"] + ev["ambiguous_set_rate"], 1.0, places=6)

    def test_run_conformal_exposes_shift_collapse_and_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cp"
            rows = run_conformal(out, alphas=(0.10,), n_cal_repeats=4)
            by_cond = {r["condition"]: r for r in rows}
            # Exchangeable clean and output_null stay near target 0.90
            self.assertGreaterEqual(by_cond["clean"]["mean_marginal_coverage"], 0.84)
            self.assertGreaterEqual(by_cond["output_null"]["mean_marginal_coverage"], 0.84)
            # Conditional P(Y|X) shift breaks marginal conformal coverage severely
            self.assertLess(by_cond["conditional_shift"]["mean_marginal_coverage"], 0.70)
            self.assertFalse(by_cond["conditional_shift"]["exchangeable"])
            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])

            out_cli = Path(tmp) / "cp-cli"
            main(["run", "conformal", "--output", str(out_cli)])
            self.assertTrue((out_cli / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
