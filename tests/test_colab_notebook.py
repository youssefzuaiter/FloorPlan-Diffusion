"""Colab notebook test: runs the generated notebook's code cells in smoke mode (tiny CPU training) against a
bundle built from fixture data, with Google Drive replaced by a local folder. Two runs: a fresh one, then a
resumed one, as after a disconnect.

    python -m unittest tests.test_colab_notebook -v
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import make_colab_notebook  # noqa: E402
import make_kaggle_bundle  # noqa: E402
from src.data.dataset import CubiCasaDataset  # noqa: E402
from tests.test_data_pipeline import write_fixture_dataset  # noqa: E402


def run_cells(local: Path, drive: Path) -> str:
    """Executes the notebook's code cells in order, as Colab would, with Drive replaced by `drive`."""
    env = {"COLAB_LOCAL": str(local), "COLAB_DRIVE": str(drive), "FLOORPLAN_SMOKE": "1"}
    out = io.StringIO()
    namespace: dict = {}
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
        for kind, source in make_colab_notebook.CELLS:
            if kind == "code":
                exec(compile(source, "<colab cell>", "exec"), namespace)
    return out.getvalue()


class TestColabNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_fixture_dataset(root / "raw")
        processed = root / "processed"
        with contextlib.redirect_stdout(io.StringIO()):
            CubiCasaDataset.build_index(root / "raw", processed)
            zip_path = make_kaggle_bundle.make_bundle(root / "bundle.zip", processed_dir=processed)
        cls.drive = root / "drive"
        cls.drive.mkdir()
        make_kaggle_bundle.make_tar(zip_path, cls.drive / "floorplan-bundle.tar.gz")
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_notebook_is_valid(self):
        nb = make_colab_notebook.notebook_json()
        self.assertEqual(nb["nbformat"], 4)
        for kind, source in make_colab_notebook.CELLS:
            if kind == "code":
                compile(source, "cell", "exec")

    def test_fresh_run_then_resume(self):
        local = self.root / "local1"
        local.mkdir()
        log = run_cells(local, self.drive)
        self.assertIn("unpacked", log)
        self.assertIn("all 34 masks present", log)  # 34 floors in the fixture index
        self.assertIn("training with batch size 2", log)
        run_dir = self.drive / "floorplan-run" / "baseline"
        self.assertTrue((run_dir / "checkpoint-2").is_dir())
        self.assertTrue((run_dir / "config.json").exists())
        self.assertTrue((run_dir / "final" / "model_ema.pt").exists())

        # Second session: a new local disk (no project copy), the same Drive folder.
        local2 = self.root / "local2"
        local2.mkdir()
        log2 = run_cells(local2, self.drive)
        self.assertIn("unpacked", log2)
        self.assertIn("resumed from checkpoint-2", log2)
        self.assertIn("training with batch size 2", log2)


if __name__ == "__main__":
    unittest.main()
