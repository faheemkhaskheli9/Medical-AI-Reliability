import hashlib
from pathlib import Path
import tempfile
import unittest

from medical_reliability.acquire import Source, acquire


class AcquisitionTest(unittest.TestCase):
    def test_checksum_terms_and_existing_file(self):
        data = b"test data"
        src = Source("test.bin", "https://example.invalid/test.bin",
                     hashlib.md5(data, usedforsecurity=False).hexdigest(), "test", 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / "fixture"
            local.write_bytes(data)
            with self.assertRaises(ValueError):
                acquire(src, root / "out", local_file=local)
            good, meta = acquire(src, root / "out", local_file=local, terms_confirmed=True)
            self.assertEqual(good.read_bytes(), data)
            self.assertEqual(meta["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(acquire(src, root / "out", terms_confirmed=True)[0], good)
            good.write_bytes(b"corruption")
            with self.assertRaises(ValueError):
                acquire(src, root / "out", local_file=local, terms_confirmed=True)

    def test_bad_local_file_not_published(self):
        src = Source("test.bin", "https://example.invalid", "0" * 32, "test", 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / "fixture"
            local.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                acquire(src, root / "out", local_file=local, terms_confirmed=True)
            self.assertFalse((root / "out" / src.filename).exists())
