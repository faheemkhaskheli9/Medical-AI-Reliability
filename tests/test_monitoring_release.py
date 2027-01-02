import json
from pathlib import Path
import tempfile
import unittest

from medical_reliability.cli import main
from medical_reliability.monitoring import ATCEstimator, DoCEstimator, run_monitoring, simulate_stream
from medical_reliability.release import GatePolicy, evaluate_release_gate, run_release_suite


class MonitoringAndReleaseTests(unittest.TestCase):
    def test_stream_scenarios_and_delayed_label_monitoring(self):
        stream = simulate_stream("benign_output_null", n_windows=10, window_size=30, shift_start=4, seed=5)
        self.assertEqual(len(stream), 10)
        self.assertFalse(stream[3].true_shifted)
        self.assertTrue(stream[4].true_shifted)
        self.assertFalse(stream[4].harmful_shift)
        with self.assertRaises(ValueError):
            simulate_stream("unknown")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mon"
            rows = run_monitoring(out, label_delay=3)
            by_key = {(r["scenario"], r["monitor"]): r for r in rows}
            # Benign output-null shift triggers input KS false alarms, but not score KS
            self.assertGreater(by_key[("benign_output_null", "input_ks")]["false_alarm_rate"], 0.4)
            self.assertLess(by_key[("benign_output_null", "score_ks")]["false_alarm_rate"], 0.25)
            # Abrupt conditional shift is caught by delayed Brier with delay >= label_delay
            cond_brier = by_key[("abrupt_conditional", "delayed_brier")]
            self.assertTrue(cond_brier["detected"])
            self.assertGreaterEqual(cond_brier["detection_delay"], 3)
            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])

    def test_label_free_atc_and_doc_estimators(self):
        # Clean validation probabilities with 20% error rate
        val_p = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.52]
        val_y = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
        atc = ATCEstimator.fit(val_p, val_y)
        doc = DoCEstimator.fit(val_p, val_y)
        # Under lower-confidence target probabilities, both estimators predict higher error
        low_conf_p = [0.55, 0.52, 0.51, 0.53, 0.54]
        self.assertGreater(atc.estimate_error(low_conf_p), 0.5)
        self.assertGreater(doc.estimate_error(low_conf_p), doc.val_error)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mon-lf"
            rows = run_monitoring(out, label_delay=3)
            by_key = {(r["scenario"], r["monitor"]): r for r in rows}
            for mon in ("atc_error", "doc_error"):
                # Label-free estimators remain accurate on benign output-null shift
                benign = by_key[("benign_output_null", mon)]
                self.assertIsNotNone(benign["est_error_mae"])
                self.assertLess(benign["est_error_mae"], 0.10)
                # Under pure conditional P(Y|X) shift, label-free error estimation degrades severely
                cond = by_key[("abrupt_conditional", mon)]
                self.assertGreater(cond["est_error_mae"], 0.15)
            self.assertIsNone(by_key[("no_shift", "input_ks")]["est_error_mae"])

    def test_release_gate_verdicts_and_planted_regressions(self):
        base = {"clean": {"n": 100, "auroc": 0.85, "brier": 0.15, "ece": 0.03, "accepted_n": 80, "accepted_error": 0.10}}
        same = {"clean": {"n": 100, "auroc": 0.85, "brier": 0.15, "ece": 0.03, "accepted_n": 80, "accepted_error": 0.10}}
        self.assertEqual(evaluate_release_gate(base, same)["verdict"], "pass")

        bad_cal = {"clean": {"n": 100, "auroc": 0.85, "brier": 0.25, "ece": 0.15, "accepted_n": 80, "accepted_error": 0.10}}
        res_fail = evaluate_release_gate(base, bad_cal)
        self.assertEqual(res_fail["verdict"], "fail")
        self.assertFalse(res_fail["auto_deploy"])
        self.assertIn("clean:brier", res_fail["failed_checks"])

        tiny = {"clean": {"n": 10, "auroc": 0.85, "brier": 0.15, "ece": 0.03, "accepted_n": 8, "accepted_error": 0.10}}
        res_inc = evaluate_release_gate(tiny, tiny, GatePolicy(min_slice_n=30))
        self.assertEqual(res_inc["verdict"], "inconclusive")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rel"
            rows = run_release_suite(out)
            self.assertTrue(all(r["matched_expectation"] for r in rows), rows)
            miscal = next(r for r in rows if r["candidate"] == "candidate_miscalibrated_same_auroc")
            self.assertAlmostEqual(miscal["clean_auroc_baseline"], miscal["clean_auroc_candidate"], places=9)
            self.assertEqual(miscal["actual_verdict"], "fail")

    def test_cli_monitor_and_release_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(["run", "monitor", "--label-delay", "2", "--output", str(root / "m")])
            main(["run", "release", "--output", str(root / "r")])
            self.assertTrue((root / "m" / "metrics.csv").exists())
            self.assertTrue((root / "r" / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
