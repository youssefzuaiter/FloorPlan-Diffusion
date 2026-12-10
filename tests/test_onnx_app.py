"""Phase 6 tests: ONNX FP16 export, ONNX CFG sampling, and the Gradio app.

Uses a small-channel model trained for 2 steps on the fixture dataset and the CPU
provider, so the tests are fast and don't depend on Core ML.

    python -m unittest tests.test_onnx_app -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gradio as gr
import numpy as np
import onnx
import torch

import app
from src.models import export_onnx
from src.models.generate import load_model, sample_cfg
from src.models.onnx_inference import OnnxFloorPlanSampler
from src.models.train import main as train_main
from tests.test_data_pipeline import write_fixture_dataset

CHANNELS = ["32", "32", "32", "32"]


class TestOnnxExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_fixture_dataset(root / "cubicasa5k")
        cls.run_dir = root / "run"
        with contextlib.redirect_stdout(io.StringIO()):
            train_main(["--dataset-dir", str(root / "cubicasa5k"), "--processed-dir", str(root / "processed"),
                        "--output-dir", str(cls.run_dir), "--batch-size", "2", "--block-out-channels", *CHANNELS,
                        "--max-steps", "2", "--checkpoint-every", "2", "--log-every", "1", "--cpu"])
            cls.exit_code = export_onnx.main(["--run-dir", str(cls.run_dir)])
        cls.onnx_dir = cls.run_dir / "onnx"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_export_writes_fp16_model_and_metadata(self):
        self.assertEqual(self.exit_code, 0)
        model = onnx.load(str(self.onnx_dir / "model_fp16.onnx"))
        weight_types = {init.data_type for init in model.graph.initializer if len(init.dims) > 1}
        self.assertEqual(weight_types, {onnx.TensorProto.FLOAT16})  # conv/linear weights are FP16
        inputs = {i.name: i.type.tensor_type.elem_type for i in model.graph.input}
        self.assertEqual(inputs["sample"], onnx.TensorProto.FLOAT)  # I/O stays float32
        info = json.loads((self.onnx_dir / "export_info.json").read_text())
        self.assertEqual(info["trained_steps"], 2)
        self.assertLess(info["check_vs_torch"]["relative"], export_onnx.MAX_RELATIVE_ERROR)
        self.assertEqual(json.loads((self.onnx_dir / "model_config.json").read_text()),
                         json.loads((self.run_dir / "model_config.json").read_text()))

    def test_checkpoint_export_records_its_step(self):
        out = self.run_dir / "onnx_ckpt"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(export_onnx.main(["--run-dir", str(self.run_dir), "--weights", str(self.run_dir / "checkpoint-2"),
                                               "--out-dir", str(out)]), 0)
        self.assertEqual(json.loads((out / "export_info.json").read_text())["trained_steps"], 2)

    def test_onnx_sampling_matches_pytorch_sampling(self):
        sampler = OnnxFloorPlanSampler(self.onnx_dir, provider="cpu")
        self.assertEqual(sampler.provider, "CPUExecutionProvider")
        calls = []
        mask = sampler.sample(60.0, 4, guidance_scale=7.5, steps=3, seed=5, progress=calls.append)
        self.assertEqual(mask.shape, (3, 256, 256))
        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_allclose(calls, [1 / 3, 2 / 3, 1.0])

        # Same constraints, seed and scheduler through the PyTorch path: the FP16 graph
        # should give nearly the same binary mask.
        config = json.loads((self.run_dir / "model_config.json").read_text())
        model = load_model(self.run_dir / "final" / "model_ema.pt", config)
        from src.data.constraints import normalize_area
        c = torch.tensor([[normalize_area(60.0, sampler.area_bounds), 4.0]])
        x = sample_cfg(model, c, guidance_scale=7.5, num_inference_steps=3, scheduler="ddim", seed=5)
        reference = (x[0] > 0).to(torch.uint8).numpy()
        self.assertGreater((mask == reference).mean(), 0.99)

    def test_fp16_cast_fix_is_needed_and_works(self):
        import onnxruntime as ort
        from onnxconverter_common import float16

        model = load_model(self.run_dir / "final" / "model_ema.pt", json.loads((self.run_dir / "model_config.json").read_text()))
        with tempfile.TemporaryDirectory() as d:
            fp32 = Path(d) / "fp32.onnx"
            torch.onnx.export(model, export_onnx.example_inputs(), str(fp32), dynamo=False, opset_version=17,
                              input_names=export_onnx.INPUT_NAMES, output_names=["noise"])
            plain = Path(d) / "plain.onnx"
            onnx.save(float16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(plain))
            with self.assertRaises(Exception):  # Cast output typed float16, node still casts to float32
                ort.InferenceSession(str(plain), providers=["CPUExecutionProvider"])
            fixed = Path(d) / "fixed.onnx"
            onnx.save(export_onnx.to_fp16(onnx.load(str(fp32))), str(fixed))
            ort.InferenceSession(str(fixed), providers=["CPUExecutionProvider"])


class TestApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_fixture_dataset(root / "cubicasa5k")
        run = root / "run"
        with contextlib.redirect_stdout(io.StringIO()):
            train_main(["--dataset-dir", str(root / "cubicasa5k"), "--processed-dir", str(root / "processed"),
                        "--output-dir", str(run), "--batch-size", "2", "--block-out-channels", *CHANNELS,
                        "--max-steps", "1", "--cpu"])
            export_onnx.main(["--run-dir", str(run)])
        cls.sampler = OnnxFloorPlanSampler(run / "onnx", provider="cpu")
        cls.out = root / "app_out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_generate_plan_outputs(self):
        with mock.patch.object(app, "OUTPUT_DIR", self.out):
            image, report, obj, summary = app.generate_plan(self.sampler, 70.0, 6, 7.5, 2, 0)
        self.assertEqual(image.shape, (512, 512, 3))
        self.assertTrue(report.startswith("### ✅ VALID") or report.startswith("### ❌ INVALID"))
        for check in ("Topology", "Code compliance", "Structure"):
            self.assertIn(check, report)
        if obj is not None:
            self.assertTrue(obj.endswith("plan.obj") and Path(obj).exists())
        self.assertIn("Asked:** 70 m², 6 rooms", summary)
        self.assertIn("2 steps", summary)

    def test_old_runs_are_pruned(self):
        with mock.patch.object(app, "OUTPUT_DIR", self.out), mock.patch.object(app, "KEEP_RUNS", 2):
            for seed in range(4):
                app.generate_plan(self.sampler, 70.0, 6, 7.5, 1, seed)
            self.assertEqual(len([p for p in self.out.iterdir() if p.is_dir()]), 2)

    def test_validation_markdown_for_a_real_shaped_plan(self):
        from src.utils.validator import DesignValidator
        from tests.test_validator import two_rooms
        from tests.test_topology_mesh import mask_from
        report = app.validation_markdown(DesignValidator(mask_from(two_rooms())))
        self.assertTrue(report.startswith("### ✅ VALID"))
        self.assertEqual(report.count("✅ Pass"), 3)

    def test_build_demo(self):
        demo = app.build_demo(self.sampler)
        self.assertIsInstance(demo, gr.Blocks)
        labels = {getattr(c, "label", None) for c in demo.blocks.values()}
        for label in ("Area (m²)", "Room count", "3D model (.obj, walls 2.8 m)"):
            self.assertIn(label, labels)


if __name__ == "__main__":
    unittest.main()
