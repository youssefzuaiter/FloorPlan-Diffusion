"""Kaggle bundle and notebook test: runs the generated notebook's code cells end to end
in smoke mode (tiny CPU training) against a bundle built from fixture data, in two
"sessions": a fresh run, then a resumed one with the first session's output attached.

    python -m unittest tests.test_kaggle_bundle -v
"""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import make_kaggle_bundle  # noqa: E402
from src.data.dataset import CubiCasaDataset  # noqa: E402
from tests.test_data_pipeline import write_fixture_dataset  # noqa: E402


def run_notebook(input_dir: Path, working_dir: Path) -> str:
    """Execute the notebook's code cells in order, as Kaggle would; returns what they printed."""
    env = {"KAGGLE_INPUT": str(input_dir), "KAGGLE_WORKING": str(working_dir), "FLOORPLAN_SMOKE": "1"}
    out = io.StringIO()
    namespace: dict = {}
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
        for kind, source in make_kaggle_bundle.CELLS:
            if kind == "code":
                exec(compile(source, "<notebook cell>", "exec"), namespace)
    return out.getvalue()


class TestKaggleBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_fixture_dataset(root / "raw")
        cls.processed = root / "processed"
        with contextlib.redirect_stdout(io.StringIO()):
            CubiCasaDataset.build_index(root / "raw", cls.processed)
        cls.zip = make_kaggle_bundle.make_bundle(root / "bundle.zip", processed_dir=cls.processed)
        # Kaggle extracts an uploaded zip into /kaggle/input/<dataset-slug>/.
        cls.input = root / "input"
        with zipfile.ZipFile(cls.zip) as zf:
            zf.extractall(cls.input / "floorplan-diffusion-kaggle")
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_bundle_contents(self):
        with zipfile.ZipFile(self.zip) as zf:
            names = set(zf.namelist())
        for required in ("src/models/train.py", "src/data/dataset.py", "requirements.txt", "DATA_LICENSE.txt",
                         "data/processed/cubicasa5k/index.csv", "data/processed/cubicasa5k/meta.json"):
            self.assertIn(f"floorplan-diffusion/{required}", names)
        self.assertTrue(any(n.endswith(".png") and "/masks/" in n for n in names))
        self.assertFalse(any("__pycache__" in n or "/outputs/" in n for n in names))

    def test_notebook_is_valid_json_with_all_cells(self):
        nb = make_kaggle_bundle.notebook_json()
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), len(make_kaggle_bundle.CELLS))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "<cell>", "exec")  # syntax check

    def test_fresh_run_then_resume(self):
        first = self.root / "session1"
        log = run_notebook(self.input, first)
        self.assertIn("copied", log)
        run_dir = first / "floorplan-diffusion" / "outputs" / "baseline"
        self.assertTrue((run_dir / "checkpoint-2").is_dir())
        with zipfile.ZipFile(first / "trained_model.zip") as zf:
            names = set(zf.namelist())
        self.assertEqual(names, {"baseline/final/model_ema.pt", "baseline/model_config.json", "baseline/train_log.csv",
                                 "baseline/config.json", "baseline/samples/grid_kaggle.png"})

        # Session 2: the first version's output is attached as an input.
        input2 = self.root / "input2"
        shutil.copytree(self.input, input2)
        shutil.copytree(first, input2 / "previous-version-output")
        log2 = run_notebook(input2, self.root / "session2")
        self.assertIn("resuming from step 2", log2)
        self.assertIn("resumed from checkpoint-2", log2)
        self.assertTrue((self.root / "session2" / "trained_model.zip").exists())


    def test_zip_as_uploaded_is_unpacked(self):
        # Kaggle may keep the uploaded zip as a file instead of unpacking it.
        as_is = self.root / "input_zip_only"
        (as_is / "floorplan-diffusion-kaggle").mkdir(parents=True)
        shutil.copy(self.zip, as_is / "floorplan-diffusion-kaggle" / "floorplan-diffusion-kaggle.zip")
        log = run_notebook(as_is, self.root / "session_zip")
        self.assertIn("unpacked", log)
        self.assertTrue((self.root / "session_zip" / "floorplan-diffusion" / "data" / "processed" / "cubicasa5k" / "index.csv").exists())

    def test_single_tar_archive_is_unpacked(self):
        # One archive file, as Kaggle mounts it: the notebook unpacks it itself.
        single = self.root / "input_tar_only"
        (single / "floorplan-bundle").mkdir(parents=True)
        make_kaggle_bundle.make_tar(self.zip, single / "floorplan-bundle" / "floorplan-bundle.tar.gz")
        log = run_notebook(single, self.root / "session_tar")
        self.assertIn("unpacked", log)
        self.assertTrue((self.root / "session_tar" / "floorplan-diffusion" / "data" / "processed" / "cubicasa5k" / "index.csv").exists())

    def test_missing_dataset_lists_what_was_found(self):
        empty = self.root / "input_none"
        (empty / "some-other-dataset").mkdir(parents=True)
        (empty / "some-other-dataset" / "notes.txt").write_text("x")
        with self.assertRaises(FileNotFoundError) as ctx:
            run_notebook(empty, self.root / "session_none")
        self.assertIn("some-other-dataset/notes.txt", str(ctx.exception))


    def test_probe_script_runs(self):
        # The probe cell's memory check, run on CPU at batch 1 (on Kaggle it runs on the GPU at each candidate size).
        namespace: dict = {}
        head = make_kaggle_bundle.PROBE.split("def probe(")[0]
        exec(compile(head, "probe_cell", "exec"), namespace)
        result = subprocess.run([sys.executable, "-c", namespace["PROBE_CODE"], "1"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)})
        self.assertEqual(result.returncode, 0, result.stderr[-800:])
        self.assertIn("batch 1: ran on cpu", result.stdout)


if __name__ == "__main__":
    unittest.main()
