import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_reliability.cli import main
from medical_reliability.site_shift import (
    SiteSplit,
    fit_group_dro,
    load_site_npz,
    run_site_shift,
    synthetic_site_splits,
    validate_site_splits,
)


def _save_splits_npz(path: Path, splits: dict[str, SiteSplit]) -> str:
    payload = {}
    for role, sp in splits.items():
        payload[f"{role}_images"] = sp.images
        payload[f"{role}_labels"] = sp.labels
        payload[f"{role}_sites"] = sp.sites
        payload[f"{role}_slides"] = sp.slides
    np.savez(path, **payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SiteShiftTests(unittest.TestCase):
    def test_validate_site_splits_rejects_slide_and_site_leakage(self):
        splits = synthetic_site_splits(41)
        validate_site_splits(splits)

        # Slide leakage between train and id_val must fail.
        leaked_slide = dict(splits)
        bad_slides = splits["id_val"].slides.copy()
        bad_slides[0] = splits["train"].slides[0]
        leaked_slide["id_val"] = SiteSplit(
            splits["id_val"].images,
            splits["id_val"].labels,
            splits["id_val"].sites,
            bad_slides,
            splits["id_val"].ids,
        )
        with self.assertRaises(ValueError) as ctx:
            validate_site_splits(leaked_slide)
        self.assertIn("slide leakage", str(ctx.exception))

        # Site overlap between train and ood_test must fail.
        leaked_site = dict(splits)
        bad_sites = np.full_like(splits["ood_test"].sites, splits["train"].sites[0])
        leaked_site["ood_test"] = SiteSplit(
            splits["ood_test"].images,
            splits["ood_test"].labels,
            bad_sites,
            splits["ood_test"].slides,
            splits["ood_test"].ids,
        )
        with self.assertRaises(ValueError) as ctx2:
            validate_site_splits(leaked_site)
        self.assertIn("disjoint", str(ctx2.exception))

    def test_load_site_npz_requires_terms_and_checksum(self):
        splits = synthetic_site_splits(41)
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "camelyon_fixture.npz"
            digest = _save_splits_npz(npz_path, splits)
            with self.assertRaises(ValueError):
                load_site_npz(npz_path, digest, terms_confirmed=False)
            with self.assertRaises(ValueError):
                load_site_npz(npz_path, "0" * 64, terms_confirmed=True)
            loaded, got_digest = load_site_npz(npz_path, digest, terms_confirmed=True)
            self.assertEqual(got_digest, digest)
            self.assertEqual(set(loaded.keys()), {"train", "id_val", "ood_val", "ood_test"})

    def test_group_dro_updates_site_weights_and_cli_runs_end_to_end(self):
        splits = synthetic_site_splits(41)
        model, final_q = fit_group_dro(
            splits["train"].images,
            splits["train"].labels,
            splits["train"].sites,
            seed=41,
            epochs=4,
        )
        self.assertAlmostEqual(sum(final_q.values()), 1.0, places=6)
        self.assertTrue(np.isfinite(model.logits(splits["ood_test"].images)).all())

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site-cli"
            main(["run", "site", "--output", str(out)])
            manifest = json.loads((out / "run.json").read_text())
            self.assertEqual(manifest["config"]["experiment"], "r04_multi_site_shift")
            self.assertTrue(manifest["config"]["patch_level_only"])
            self.assertFalse(manifest["clinical_validation"])
            self.assertEqual(manifest["config"]["split_sites"]["ood_test"], [2])

            # Verified local NPZ path end-to-end.
            npz_path = Path(tmp) / "local_site.npz"
            digest = _save_splits_npz(npz_path, splits)
            out_local = Path(tmp) / "site-local"
            rows = run_site_shift(out_local, npz_path, digest, terms_confirmed=True, epochs=4)
            # 3 eval splits x 2 algorithms x 2 calibration modes = 12 aggregate rows.
            self.assertEqual(len(rows), 12)
            local_manifest = json.loads((out_local / "run.json").read_text())
            self.assertEqual(local_manifest["config"]["source"], "local_site_npz")
            self.assertEqual(local_manifest["config"]["data_sha256"], digest)


if __name__ == "__main__":
    unittest.main()
