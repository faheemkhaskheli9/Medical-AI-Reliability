import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from medical_reliability.acquire import inspect_dataset
from medical_reliability.image_data import file_hash
from medical_reliability.medmnistc import inspect_medmnistc_zip, load_medmnistc_zip


def _write_medmnistc_zip(path: Path, corruptions: dict[str, tuple[np.ndarray, np.ndarray]], prefix="breastmnist"):
    with zipfile.ZipFile(path, "w") as zf:
        for name, (imgs, labels) in corruptions.items():
            buf = io.BytesIO()
            np.savez_compressed(buf, test_images=imgs, test_labels=labels)
            zf.writestr(f"{prefix}/{name}.npz", buf.getvalue())
    return file_hash(path)


class MedMNISTCAdapterTests(unittest.TestCase):
    def test_load_and_exact_downsampling(self):
        rng = np.random.default_rng(12)
        labels = np.array([0, 1, 0, 1], dtype=np.uint8)
        stacked_labels = np.tile(labels[:, None], (5, 1))
        # 56x56 (2x factor of 28) with known constant per-severity values.
        imgs = np.concatenate(
            [np.full((4, 56, 56), sev * 40, dtype=np.uint8) for sev in range(1, 6)],
            axis=0,
        )
        imgs_noise = rng.integers(0, 255, size=(20, 28, 28), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "breastmnist.zip"
            sha = _write_medmnistc_zip(
                archive,
                {"contrast": (imgs, stacked_labels), "gaussian_noise": (imgs_noise, stacked_labels)},
            )
            info = inspect_medmnistc_zip(archive, sha, terms_confirmed=True)
            self.assertEqual(info["corruptions"], ["contrast", "gaussian_noise"])
            inspected = inspect_dataset("breastmnist-c", archive, {"sha256": sha})
            self.assertEqual(inspected["status"], "verified_medmnistc_archive")

            conds, meta = load_medmnistc_zip(
                archive, sha, labels, terms_confirmed=True, target_size=28
            )
            self.assertEqual(len(conds), 10)
            self.assertTrue(meta["downsampled"])
            self.assertEqual(meta["source_resolutions"], [[28, 28], [56, 56]])
            c3 = next(c for c in conds if c.corruption == "contrast" and c.severity == 3)
            self.assertEqual(c3.images.shape, (4, 28, 28))
            np.testing.assert_allclose(c3.images, 120.0 / 255.0, atol=1e-6)

    def test_rejects_bad_terms_hash_labels_and_traversal(self):
        labels = np.array([0, 1, 0, 1], dtype=np.uint8)
        stacked_labels = np.tile(labels[:, None], (5, 1))
        imgs = np.zeros((20, 28, 28), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "c.zip"
            sha = _write_medmnistc_zip(archive, {"blur": (imgs, stacked_labels)})
            with self.assertRaises(ValueError):
                load_medmnistc_zip(archive, sha, labels, terms_confirmed=False)
            with self.assertRaises(ValueError):
                load_medmnistc_zip(archive, "deadbeef", labels, terms_confirmed=True)
            with self.assertRaises(ValueError):
                load_medmnistc_zip(archive, sha, np.array([1, 1, 0, 1]), terms_confirmed=True)

            bad_zip = Path(tmp) / "traversal.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.npz", b"bad")
            with self.assertRaisesRegex(ValueError, "unsafe archive member"):
                inspect_medmnistc_zip(bad_zip, file_hash(bad_zip), terms_confirmed=True)


if __name__ == "__main__":
    unittest.main()
