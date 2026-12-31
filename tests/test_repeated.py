import json
from pathlib import Path
import tempfile
import unittest

from medical_reliability.repeated import run_repeated, summarize


class RepeatabilityTest(unittest.TestCase):
    def test_matched_contrast_and_missing(self):
        runs = {
            1: [{"method": "base", "loss": 1.}, {"method": "new", "loss": 3.}],
            2: [{"method": "base", "loss": 2.}, {"method": "new", "loss": 2.}],
            3: [{"method": "base", "loss": 4.}, {"method": "new", "loss": None}],
        }
        rows = summarize(runs, ("method",), ("loss",), (0, "base"))
        delta = next(r for r in rows if r["contrast"] == "minus_base")
        self.assertEqual(delta["n_seeds"], 3)
        self.assertEqual(delta["n_valid"], 2)
        self.assertEqual(delta["mean"], 1.)
        self.assertAlmostEqual(delta["sample_sd"], 2**.5)
        runs[3].pop()
        with self.assertRaises(ValueError):
            summarize(runs, ("method",), ("loss",))

    def test_hash_lock_and_duplicate_seed(self):
        def runner(path, seed, data_seed):
            path.mkdir()
            (path / "run.json").write_text(json.dumps({"input_hashes": {"data": data_seed}}))
            return [{"method": "base", "loss": float(seed)}]

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            kwargs = {"group_keys": ("method",), "metric_keys": ("loss",)}
            with self.assertRaises(ValueError):
                run_repeated(output, runner, seeds=(1, 1), **kwargs)
            self.assertFalse(output.exists())
            rows = run_repeated(output, runner, seeds=(1, 2), **kwargs)
            self.assertEqual(rows[0]["mean"], 1.5)
            self.assertTrue((output / "repeat.json").exists())
            with self.assertRaises(FileExistsError):
                run_repeated(output, runner, seeds=(1, 2), **kwargs)

            def changed(path, seed, data_seed):
                return runner(path, seed, data_seed + seed)

            with self.assertRaisesRegex(ValueError, "input hashes changed"):
                run_repeated(Path(tmp) / "changed", changed, seeds=(1, 2), **kwargs)

    def test_local_npz_repeat_cli(self):
        import numpy as np

        from medical_reliability.cli import main
        from medical_reliability.image_data import file_hash, toy_splits

        toy = toy_splits(7)
        arrays = {}
        for role, split in toy.items():
            arrays[role + "_images"] = (split.images[:12] * 255).astype(np.uint8)
            arrays[role + "_labels"] = split.labels[:12, None]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz = root / "binary.npz"
            np.savez(npz, **arrays)
            digest = file_hash(npz)
            with self.assertRaises(SystemExit):
                main(["run", "repeat", "--dataset", str(npz), "--output", str(root / "bad")])
            out = root / "local-repeat"
            main(["run", "repeat", "--dataset", str(npz), "--sha256", digest,
                  "--confirm-data-terms", "--seeds", "41", "42", "--output", str(out)])
            meta = json.loads((out / "repeat.json").read_text())
            self.assertEqual(meta["status"], "completed_local_repeatability_pilot")
            self.assertEqual(meta["training_seeds"], [41, 42])
            self.assertFalse(meta["clinical_validation"])
            self.assertTrue((out / "summary.csv").exists())
            self.assertTrue((out / "seed_metrics.csv").exists())

