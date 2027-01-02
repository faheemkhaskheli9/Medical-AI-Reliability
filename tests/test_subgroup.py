import json
from pathlib import Path
import tempfile
import unittest

from medical_reliability.cli import main
from medical_reliability.subgroup import run_subgroup_benchmark


class SubgroupCalibrationTests(unittest.TestCase):
    def test_subgroup_platt_improves_minority_and_flags_small_slice_inconclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub"
            rows = run_subgroup_benchmark(out, min_group_n=30)
            by_key = {(r["condition"], r["method"]): r for r in rows}

            # Small slice must be marked inconclusive and never fit a subgroup calibrator
            for method in ("raw", "global_platt", "subgroup_platt"):
                small = by_key[("small_underpowered", method)]
                self.assertEqual(small["status"], "inconclusive")
                self.assertFalse(small["powered"])
                self.assertFalse(small["subgroup_calibrator_fitted"])

            # Subgroup Platt should reduce Brier on minority_shifted vs global Platt
            min_global = by_key[("minority_shifted", "global_platt")]
            min_sub = by_key[("minority_shifted", "subgroup_platt")]
            self.assertLess(min_sub["brier"], min_global["brier"])
            self.assertTrue(min_sub["subgroup_calibrator_fitted"])

            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])

            out_cli = Path(tmp) / "sub-cli"
            main(["run", "subgroup", "--output", str(out_cli)])
            self.assertTrue((out_cli / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
