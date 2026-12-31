import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from medical_reliability.cli import main
from medical_reliability.image_data import file_hash, toy_splits
from medical_reliability.image_model import TinyCNN
from medical_reliability.metrics import (
    aurc,
    group_selective_metrics,
    matched_coverage_risk,
    risk_coverage_by_score,
    selective_by_score,
)
from medical_reliability.uncertainty import (
    MCDropoutAdapter,
    TinyCNNEnsemble,
    binary_entropy,
    selection_scores,
    summarize_member_probabilities,
)


class UncertaintyAndSelectiveTests(unittest.TestCase):
    def test_entropy_and_epistemic_decomposition(self):
        np.testing.assert_allclose(binary_entropy([0.5]), [np.log(2.0)], atol=1e-9)
        identical = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2]])
        s_id = summarize_member_probabilities(identical)
        np.testing.assert_allclose(s_id["mutual_information"], [0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(s_id["member_std"], [0.0, 0.0], atol=1e-9)

        disagree = np.array([[0.9, 0.1], [0.1, 0.9]])
        s_dis = summarize_member_probabilities(disagree)
        np.testing.assert_allclose(s_dis["mean_prob"], [0.5, 0.5])
        self.assertTrue((s_dis["mutual_information"] > 0.3).all())
        self.assertTrue((s_dis["member_std"] > 0.39).all())
        scores = selection_scores(s_dis)
        self.assertTrue((scores["neg_mutual_information"] < 0).all())

    def test_matched_coverage_and_group_abstention_with_ties(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([0.9, 0.6, 0.8, 0.1])  # errors at index 2 (0.8 vs 0)
        # Higher score = more certain; tie at index 1 and 2
        score = np.array([0.95, 0.5, 0.5, 0.9])
        curve = risk_coverage_by_score(y, p, score)
        self.assertEqual([r["accepted_n"] for r in curve], [1, 2, 4])
        self.assertAlmostEqual(aurc(curve), 0.125)
        matched = matched_coverage_risk(y, p, score, target_coverage=0.5)
        self.assertEqual(matched["matched_accepted_n"], 2)
        self.assertEqual(matched["matched_accepted_error"], 0.0)
        matched75 = matched_coverage_risk(y, p, score, target_coverage=0.75)
        # Tie at 0.5 forces coverage to jump to 1.0 (all 4 accepted)
        self.assertEqual(matched75["matched_accepted_n"], 4)
        self.assertAlmostEqual(matched75["matched_accepted_error"], 0.25)

        fixed = selective_by_score(y, p, score, score_threshold=0.9)
        self.assertEqual(fixed["accepted_n"], 2)
        self.assertEqual(fixed["accepted_error"], 0.0)

        groups = group_selective_metrics(y, p, score, score_threshold=0.9, groups=["A", "B", "B", "A"])
        by_group = {g["group"]: g for g in groups}
        self.assertEqual(by_group["A"]["coverage"], 1.0)
        self.assertEqual(by_group["B"]["coverage"], 0.0)
        self.assertIsNone(by_group["B"]["accepted_error"])

    def test_mc_dropout_and_ensemble_determinism(self):
        splits = toy_splits(7)
        train, val, test = splits["train"], splits["val"], splits["test"]
        model = TinyCNN.initialize(7).fit(train.images[:32], train.labels[:32], seed=7, epochs=3)
        mc1 = MCDropoutAdapter(model, n_passes=6, dropout_rate=0.25, seed=99).predict_summary(test.images[:8])
        mc2 = MCDropoutAdapter(model, n_passes=6, dropout_rate=0.25, seed=99).predict_summary(test.images[:8])
        np.testing.assert_allclose(mc1["mean_prob"], mc2["mean_prob"])
        np.testing.assert_allclose(mc1["mutual_information"], mc2["mutual_information"])
        self.assertTrue((mc1["member_std"] > 0).any())

        ens = TinyCNNEnsemble.fit(train.images[:32], train.labels[:32], seeds=(7, 8), epochs=3)
        ens_cal = ens.calibrate(val.images[:16], val.labels[:16])
        summary = ens_cal.predict_summary(test.images[:8])
        self.assertEqual(summary["mean_prob"].shape, (8,))
        self.assertTrue((summary["mutual_information"] >= 0).all())

    def test_selective_cli_with_verified_local_medmnistc_fixture(self):
        toy = toy_splits(7)
        arrays = {}
        for role, split in toy.items():
            arrays[role + "_images"] = (split.images[:12] * 255).astype(np.uint8)
            arrays[role + "_labels"] = split.labels[:12, None]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz = root / "clean.npz"
            np.savez(npz, **arrays)
            npz_sha = file_hash(npz)

            # Build a tiny 2-corruption 56x56 MedMNIST-C archive aligned to clean test labels
            test_u8 = arrays["test_images"]
            test_56 = np.repeat(np.repeat(test_u8, 2, axis=1), 2, axis=2)
            stacked_imgs = np.concatenate([test_56 for _ in range(5)], axis=0)
            stacked_labels = np.tile(arrays["test_labels"], (5, 1))
            c_zip = root / "breastmnist.zip"
            with zipfile.ZipFile(c_zip, "w") as zf:
                for cname in ("contrast", "speckle_noise"):
                    buf = io.BytesIO()
                    np.savez_compressed(buf, test_images=stacked_imgs, test_labels=stacked_labels)
                    zf.writestr(f"breastmnist/{cname}.npz", buf.getvalue())
            c_sha = file_hash(c_zip)

            out = root / "sel-medmnistc"
            main([
                "run", "selective",
                "--dataset", str(npz), "--sha256", npz_sha, "--confirm-data-terms",
                "--medmnistc", str(c_zip), "--medmnistc-sha256", c_sha,
                "--ensemble-size", "2", "--mc-passes", "4",
                "--output", str(out),
            ])
            manifest = json.loads((out / "run.json").read_text())
            self.assertEqual(manifest["status"], "completed_local_research_pilot")
            self.assertEqual(manifest["config"]["corruption_source"], "medmnistc_archive")
            self.assertTrue(manifest["config"]["medmnistc"]["downsampled"])
            self.assertTrue((out / "metrics.csv").exists())
            self.assertTrue((out / "risk_coverage.csv").exists())


if __name__ == "__main__":
    unittest.main()
