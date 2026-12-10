"""Phase 2 model and training-loop tests.

    python -m unittest tests.test_models -v
"""

import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler
from PIL import Image

from src.data.constraints import NULL_INDEX
from src.models import generate
from src.models.train import list_checkpoints, main as train_main, make_noise_scheduler
from src.models.unet import (
    BLOCK_OUT_CHANNELS, MAX_ROOM_COUNT, TIME_CONDITIONING_PREFIXES, ConstraintEncoder, FloorPlanUNet,
)
from tests.test_data_pipeline import write_fixture_dataset


class TestConstraintEncoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.enc = ConstraintEncoder(dim=512)
        self.c = torch.tensor([[0.2, 3.0], [0.8, 12.0], [0.5, 200.0]])

    def test_two_512d_tokens(self):
        self.assertEqual(self.enc(self.c).shape, (3, 2, 512))

    def test_drop_swaps_in_null_tokens(self):
        tokens = self.enc(self.c, drop=torch.tensor([[True, False], [False, True], [True, True]]))
        for row in (0, 2):
            torch.testing.assert_close(tokens[row, 0], self.enc.null_area)
        for row in (1, 2):
            torch.testing.assert_close(tokens[row, 1], self.enc.room_count(torch.tensor(NULL_INDEX)))
        torch.testing.assert_close(tokens[0, 1], self.enc(self.c)[0, 1])  # undropped token unchanged

    def test_room_count_clamped(self):
        too_many = self.enc(torch.tensor([[0.5, 1000.0]]))[0, 1]
        torch.testing.assert_close(too_many, self.enc(torch.tensor([[0.5, float(MAX_ROOM_COUNT)]]))[0, 1])

    def test_nearby_areas_get_distinct_tokens(self):
        a = self.enc(torch.tensor([[0.50, 5.0], [0.51, 5.0]]))[:, 0]
        self.assertGreater((a[0] - a[1]).abs().max().item(), 1e-4)


class TestFloorPlanUNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = FloorPlanUNet().eval()

    def test_architecture(self):
        unet = self.model.unet
        self.assertEqual(tuple(unet.config.block_out_channels), (64, 128, 256, 512))
        self.assertEqual(unet.config.in_channels, 3)
        cross = [name for name, m in unet.named_modules() if name.endswith("attn2")]
        self.assertEqual(cross, ["mid_block.attentions.0.transformer_blocks.0.attn2"])  # bottleneck only
        attn = unet.mid_block.attentions[0].transformer_blocks[0].attn2
        self.assertEqual(attn.to_k.in_features, 512)
        self.assertEqual(attn.heads, 8)

    def test_forward_shape_and_bottleneck_resolution(self):
        shapes = {}
        hook = self.model.unet.mid_block.register_forward_hook(lambda m, i, o: shapes.__setitem__("mid", o.shape))
        try:
            with torch.no_grad():
                out = self.model(torch.randn(1, 3, 256, 256), torch.tensor([500]), torch.tensor([[0.4, 6.0]]))
        finally:
            hook.remove()
        self.assertEqual(out.shape, (1, 3, 256, 256))
        self.assertEqual(tuple(shapes["mid"]), (1, 512, 32, 32))

    def test_constraints_change_the_prediction(self):
        x, t = torch.randn(1, 3, 256, 256), torch.tensor([300])
        with torch.no_grad():
            a = self.model(x, t, torch.tensor([[0.2, 3.0]]))
            b = self.model(x, t, torch.tensor([[0.9, 15.0]]))
            dropped = self.model(x, t, torch.tensor([[0.2, 3.0]]), drop=torch.tensor([[True, True]]))
        self.assertGreater((a - b).abs().max().item(), 1e-5)
        self.assertGreater((a - dropped).abs().max().item(), 1e-5)


class TestTimeConditioning(unittest.TestCase):
    # 64 channels = 2 per norm group. With 32 channels every group is one channel, and GroupNorm removes a
    # per-channel offset such as the time embedding completely, so the path would be inert in the test.
    SMALL = (64, 64, 64, 64)

    def setUp(self):
        torch.manual_seed(0)
        self.base = FloorPlanUNet(self.SMALL).eval()
        self.tuned = FloorPlanUNet(self.SMALL, time_conditioning=True).eval()
        missing, unexpected = self.tuned.load_state_dict(self.base.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(missing and all(k.startswith(TIME_CONDITIONING_PREFIXES) for k in missing))
        self.tuned.zero_init_time_conditioning()
        self.x, self.t, self.c = torch.randn(2, 3, 64, 64), torch.tensor([400, 700]), torch.tensor([[0.3, 4.0], [0.7, 9.0]])

    def test_starts_identical_to_the_model_without_it(self):
        with torch.no_grad():
            torch.testing.assert_close(self.tuned(self.x, self.t, self.c), self.base(self.x, self.t, self.c))

    def test_path_is_live_after_it_gets_weights(self):
        torch.nn.init.normal_(self.tuned.unet.class_embedding.linear_2.weight, std=0.1)
        with torch.no_grad():
            changed = (self.tuned(self.x, self.t, self.c) - self.base(self.x, self.t, self.c)).abs().max().item()
            other = self.tuned(self.x, self.t, torch.tensor([[0.9, 15.0], [0.1, 2.0]]))
            same = self.tuned(self.x, self.t, self.c)
            dropped = self.tuned(self.x, self.t, self.c, drop=torch.ones(2, 2, dtype=torch.bool))
        self.assertGreater(changed, 1e-2)
        self.assertGreater((other - same).abs().max().item(), 1e-2)  # different constraints -> different output
        self.assertGreater((dropped - same).abs().max().item(), 1e-2)  # null tokens -> different output

    def test_load_model_rebuilds_it_from_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model_ema.pt"
            torch.save(self.tuned.state_dict(), path)
            config = {"block_out_channels": list(self.SMALL), "time_conditioning": True}
            model = generate.load_model(path, config)
            self.assertTrue(model.time_conditioning and model.unet.class_embedding is not None)
            with torch.no_grad():
                torch.testing.assert_close(model(self.x, self.t, self.c), self.tuned(self.x, self.t, self.c))
            # Configs written before the option existed have no key and must still build the old model.
            torch.save(self.base.state_dict(), Path(d) / "old.pt")
            old = generate.load_model(Path(d) / "old.pt", {"block_out_channels": list(self.SMALL)})
            self.assertFalse(old.time_conditioning)
            self.assertIsNone(old.unet.class_embedding)

    def test_finetune_run_starts_from_weights_and_records_the_flag(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fixture_dataset(root / "cubicasa5k")
            common = ["--dataset-dir", str(root / "cubicasa5k"), "--processed-dir", str(root / "processed"),
                      "--batch-size", "2", "--block-out-channels", "32", "32", "32", "32",
                      "--checkpoint-every", "100", "--log-every", "1", "--warmup-steps", "1", "--cpu"]
            with contextlib.redirect_stdout(io.StringIO()):
                train_main([*common, "--output-dir", str(root / "base"), "--max-steps", "2"])
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    train_main([*common, "--output-dir", str(root / "tuned"), "--max-steps", "3",
                                "--init-from", str(root / "base" / "final" / "model_ema.pt"),
                                "--time-conditioning", "--lr-schedule", "cosine"])
            self.assertIn("initialized from", log.getvalue())
            config = json.loads((root / "tuned" / "model_config.json").read_text())
            self.assertTrue(config["time_conditioning"])
            state = torch.load(root / "tuned" / "final" / "model_ema.pt", weights_only=True)
            self.assertIn("unet.class_embedding.linear_2.weight", state)
            model = generate.load_model(root / "tuned" / "final" / "model_ema.pt", config)
            self.assertTrue(model.time_conditioning)
            with open(root / "tuned" / "train_log.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["step"]) for r in rows], [1, 2, 3])
            self.assertAlmostEqual(float(rows[-1]["lr"]), 0.0, places=6)  # cosine decay ends at 0


class TestTraining(unittest.TestCase):
    def test_noise_scheduler(self):
        s = make_noise_scheduler()
        self.assertEqual(s.config.num_train_timesteps, 1000)
        self.assertEqual(s.config.prediction_type, "epsilon")
        abar = s.alphas_cumprod
        self.assertTrue((abar[1:] < abar[:-1]).all() and abar[0] > 0.99 and abar[-1] < 1e-3)

    def test_train_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fixture_dataset(root / "cubicasa5k")
            out = root / "run"
            common = ["--dataset-dir", str(root / "cubicasa5k"), "--processed-dir", str(root / "processed"),
                      "--output-dir", str(out), "--batch-size", "2", "--block-out-channels", "32", "32", "32", "32",
                      "--checkpoint-every", "2", "--keep-checkpoints", "2", "--log-every", "1", "--warmup-steps", "2",
                      "--cpu"]
            with contextlib.redirect_stdout(io.StringIO()):
                train_main([*common, "--max-steps", "6"])
                self.assertEqual([p.name for p in list_checkpoints(out)], ["checkpoint-4", "checkpoint-6"])
                self.assertTrue((out / "final" / "model.pt").exists() and (out / "final" / "model_ema.pt").exists())
                with self.assertRaises(SystemExit):  # refuses to overwrite an existing run
                    train_main([*common, "--max-steps", "8"])
                # Pretend steps 5-6 were lost: resume from checkpoint-4.
                for p in list_checkpoints(out)[1:]:
                    shutil.rmtree(p)
                train_main([*common, "--max-steps", "8", "--resume"])
            with open(out / "train_log.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["step"]) for r in rows], list(range(1, 9)))  # no duplicate steps
            self.assertTrue(all(float(r["loss"]) > 0 for r in rows))
            self.assertEqual([p.name for p in list_checkpoints(out)], ["checkpoint-6", "checkpoint-8"])
            state = torch.load(out / "final" / "model_ema.pt", weights_only=True)
            self.assertIn("constraint_encoder.area_mlp.0.weight", state)


class TestStopFile(unittest.TestCase):
    def test_stop_file_saves_a_checkpoint_and_resume_finishes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fixture_dataset(root / "cubicasa5k")
            out = root / "run"
            out.mkdir()
            (out / "STOP").touch()  # asks the run to stop after its first step
            common = ["--dataset-dir", str(root / "cubicasa5k"), "--processed-dir", str(root / "processed"),
                      "--output-dir", str(out), "--batch-size", "2", "--block-out-channels", "32", "32", "32", "32",
                      "--checkpoint-every", "100", "--log-every", "1", "--warmup-steps", "2", "--cpu"]
            with contextlib.redirect_stdout(io.StringIO()) as log:
                train_main([*common, "--max-steps", "3"])
            self.assertIn("stop requested: stopped at step 1", log.getvalue())
            self.assertEqual([p.name for p in list_checkpoints(out)], ["checkpoint-1"])
            self.assertFalse((out / "final").exists())  # a stopped run is not finished
            self.assertFalse((out / "STOP").exists())

            with contextlib.redirect_stdout(io.StringIO()) as log2:
                train_main([*common, "--max-steps", "3", "--resume"])
            self.assertIn("resumed from checkpoint-1", log2.getvalue())
            self.assertTrue((out / "final" / "model_ema.pt").exists())


class _StubModel(torch.nn.Module):
    """Deterministic stand-in for FloorPlanUNet that records how it is called."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls = []

    def forward(self, x, timesteps, constraints, drop=None):
        self.calls.append(None if drop is None else drop.clone())
        if drop is None:
            return 0.1 * x + constraints[:, :1, None, None]
        return 0.2 * x


class TestGenerate(unittest.TestCase):
    def test_two_passes_per_step_blended_with_guidance_formula(self):
        constraints = torch.tensor([[0.3, 4.0], [0.7, 9.0]])
        g, steps = 7.5, 5
        model = _StubModel()
        out = generate.sample_cfg(model, constraints, guidance_scale=g, num_inference_steps=steps, image_size=8, seed=3)
        self.assertEqual(len(model.calls), 2 * steps)
        self.assertTrue(all(c is None for c in model.calls[0::2]))  # conditional pass
        self.assertTrue(all(c is not None and c.all() for c in model.calls[1::2]))  # both tokens null

        # Reference: the same DDIM loop written out with the blend formula.
        sched = DDIMScheduler.from_config(make_noise_scheduler().config, timestep_spacing="trailing")
        sched.set_timesteps(steps)
        gen = torch.Generator().manual_seed(3)
        x = torch.randn((2, 3, 8, 8), generator=gen)
        for t in sched.timesteps:
            cond, uncond = 0.1 * x + constraints[:, :1, None, None], 0.2 * x
            x = sched.step(uncond + g * (cond - uncond), t, x, generator=gen).prev_sample
        torch.testing.assert_close(out, x)

    def test_guidance_one_runs_only_the_conditional_pass(self):
        constraints = torch.tensor([[0.3, 4.0]])
        for scheduler in ("ddim", "ddpm"):
            model = _StubModel()
            out = generate.sample_cfg(model, constraints, guidance_scale=1.0, num_inference_steps=4, image_size=8,
                                      scheduler=scheduler, seed=1)
            self.assertEqual(len(model.calls), 4, scheduler)  # one pass per step, no null-token pass
            self.assertTrue(all(c is None for c in model.calls), scheduler)
            self.assertEqual(tuple(out.shape), (1, 3, 8, 8))

    def test_ddim_starts_at_the_last_training_timestep(self):
        """Trailing spacing starts at t=999; the leading default (t=980) gave speckled samples."""

        class Recorder(_StubModel):
            first_t = None

            def forward(self, x, timesteps, constraints, drop=None):
                if self.first_t is None:
                    self.first_t = int(timesteps[0])
                return super().forward(x, timesteps, constraints, drop)

        constraints = torch.tensor([[0.3, 4.0]])
        for spacing, first in (("trailing", 999), ("leading", 980)):
            model = Recorder()
            generate.sample_cfg(model, constraints, num_inference_steps=50, image_size=8, timestep_spacing=spacing)
            self.assertEqual(model.first_t, first, spacing)

    def test_measure_counts_rooms_separated_by_walls(self):
        mask = np.zeros((3, 64, 64), np.uint8)
        mask[1, 10:40, 10:50] = 1  # 30 x 40 px of room at 10 cm/px
        mask[0, 10:40, 29:31] = 1  # an interior wall splits it into two 30 x 19 px rooms
        mask[1, 60:62, 60:62] = 1  # a 0.04 m² speck: not a room
        area, rooms = generate.measure(mask, cm_per_px=10)
        # Each room: 570 px + half of its 94 boundary px, at 0.01 m² per px.
        self.assertAlmostEqual(area, 2 * (570 + 94 / 2) * 0.01, places=6)
        self.assertEqual(rooms, 2)
        mask[0] = 0  # without the wall the two rooms merge
        self.assertEqual(generate.measure(mask, cm_per_px=10)[1], 1)

    def test_render_layers_openings_over_walls_over_rooms(self):
        mask = np.zeros((3, 4, 4), np.uint8)
        mask[1] = 1
        mask[0, 0] = 1
        mask[2, 0, 0] = 1
        rgb = generate.render(mask)
        self.assertEqual(tuple(rgb[0, 0]), generate.OPENING_RGB)
        self.assertEqual(tuple(rgb[0, 1]), generate.WALL_RGB)
        self.assertEqual(tuple(rgb[2, 2]), generate.ROOM_RGB)

    def test_save_grid_is_2x2(self):
        masks = np.zeros((4, 3, 256, 256), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            path = generate.save_grid(masks, ["a\nb"] * 4, Path(d) / "g.png")
            with Image.open(path) as im:
                w, h = im.size
        self.assertEqual(w, 2 * 512 + 3 * 6)
        self.assertGreater(h, 2 * 512)

    def test_generate_end_to_end_from_final_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fixture_dataset(root / "cubicasa5k")
            run = root / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(["--dataset-dir", str(root / "cubicasa5k"), "--processed-dir", str(root / "processed"),
                            "--output-dir", str(run), "--batch-size", "2", "--block-out-channels", "32", "32", "32", "32",
                            "--max-steps", "2", "--checkpoint-every", "2", "--cpu"])
                config = json.loads((run / "model_config.json").read_text())
                self.assertEqual(config["block_out_channels"], [32, 32, 32, 32])
                low, high = config["area_bounds_m2"]
                self.assertLess(low, high)
                for weights in (run / "final" / "model_ema.pt", run / "checkpoint-2"):
                    out = root / f"{weights.name}.png"
                    generate.main(["--run-dir", str(run), "--weights", str(weights), "--steps", "2", "--cpu",
                                   "--area-m2", str((low + high) / 2), "--room-count", "3", "5", "7", "9", "--out", str(out)])
                    self.assertTrue(out.exists())
            # The checkpoint's EMA copy is what gets loaded by default.
            ema_state = generate.load_model(run / "checkpoint-2", config).state_dict()
            final_ema = torch.load(run / "final" / "model_ema.pt", weights_only=True)
            for k in ("constraint_encoder.null_area", "unet.conv_out.weight"):
                torch.testing.assert_close(ema_state[k], final_ema[k])


if __name__ == "__main__":
    unittest.main()
