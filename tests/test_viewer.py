from pathlib import Path
import tempfile
import unittest

from medical_reliability.cli import main
from medical_reliability.monitoring import run_monitoring
from medical_reliability.release import run_release_suite
from medical_reliability.viewer import load_run_bundle, render_viewer


class ViewerTests(unittest.TestCase):
    def test_viewer_combines_monitor_and_release_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mon_dir = root / "mon"
            rel_dir = root / "rel"
            run_monitoring(mon_dir, n_dev_windows=6, n_windows=8, window_size=30, shift_start=4, label_delay=2)
            run_release_suite(rel_dir)
            out_html = root / "viewer.html"
            main(["view", "--runs", str(mon_dir), str(rel_dir), "--output", str(out_html)])
            self.assertTrue(out_html.exists())
            content = out_html.read_text(encoding="utf-8")
            self.assertIn("not clinical safety certification", content.lower())
            self.assertIn("r07_drift_monitoring_replay", content)
            self.assertIn("rel017_release_regression_gate", content)
            self.assertNotIn("<script src=", content)
            self.assertNotIn("http://", content)
            self.assertNotIn("https://", content)
            with self.assertRaises(FileExistsError):
                render_viewer([mon_dir], out_html)

    def test_viewer_rejects_incomplete_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_run_bundle(Path(tmp))


if __name__ == "__main__":
    unittest.main()
