"""CFG sampling with the ONNX export of the U-Net (see export_onnx.py).

The exported graph has a fixed batch of 2: row 0 carries the constraints, row 1 the
learned null tokens. One runtime call per step therefore gives both CFG predictions,
the same arithmetic as generate.py's two calls:

    eps = uncond + guidance_scale * (cond - uncond)

Execution provider, measured on an M2 (2026-10-07, one step = one batch-2 call):
    Core ML, ML Program, CPU+GPU   0.27 s/step   (50 steps ~ 14 s; ~5 s compile at load)
    CPU                            4.35 s/step   (fp16), 4.59 s/step (fp32)
    Core ML with the Neural Engine 18.6 s/step   (so "ALL" compute units are not used)
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from diffusers import DDIMScheduler

from src.data.constraints import AreaBounds, normalize_area
from src.models.train import make_noise_scheduler

COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU", "RequireStaticInputShapes": "1"}


def make_session(model_path: Path, provider: str = "auto") -> ort.InferenceSession:
    """provider: 'auto' (CUDA, else Core ML on Apple GPUs, else CPU), 'coreml', 'cuda' or 'cpu'."""
    available = ort.get_available_providers()
    options = ort.SessionOptions()
    options.log_severity_level = 3  # hide constant-folding notices about fp16 Sqrt on CPU
    if provider == "auto":
        provider = "cuda" if "CUDAExecutionProvider" in available else "coreml" if "CoreMLExecutionProvider" in available else "cpu"
    providers = {
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "coreml": [("CoreMLExecutionProvider", COREML_OPTIONS), "CPUExecutionProvider"],
        "cpu": ["CPUExecutionProvider"],
    }[provider]
    return ort.InferenceSession(str(model_path), sess_options=options, providers=providers)


class OnnxFloorPlanSampler:
    def __init__(self, onnx_dir: Path, provider: str = "auto", model_name: str = "model_fp16.onnx"):
        onnx_dir = Path(onnx_dir)
        self.model_config = json.loads((onnx_dir / "model_config.json").read_text())
        self.export_info = json.loads((onnx_dir / "export_info.json").read_text())
        self.area_bounds = AreaBounds(*self.model_config["area_bounds_m2"])
        self.image_size = self.model_config["image_size"]
        self.session = make_session(onnx_dir / model_name, provider)
        self.provider = self.session.get_providers()[0]

    def sample(self, area_m2: float, room_count: int, guidance_scale: float = 7.5, steps: int = 50,
               seed: int = 0, progress=None) -> np.ndarray:
        """One floor plan for the requested constraints -> (3, H, W) uint8 mask of 0/1."""
        # Trailing spacing starts at t=999; the default starts at 980 and gave speckled samples (see generate.sample_cfg).
        scheduler = DDIMScheduler.from_config(make_noise_scheduler().config, timestep_spacing="trailing")
        scheduler.set_timesteps(steps)
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn((1, 3, self.image_size, self.image_size), generator=generator)
        constraint = [normalize_area(area_m2, self.area_bounds), float(room_count)]
        constraints = np.array([constraint, constraint], np.float32)
        drop = np.array([[False, False], [True, True]])
        for i, t in enumerate(scheduler.timesteps):
            noisy = np.repeat(x.numpy().astype(np.float32), 2, axis=0)
            eps = self.session.run(None, {
                "sample": noisy, "timestep": np.array([int(t), int(t)], np.int64),
                "constraints": constraints, "drop": drop,
            })[0]
            cond, uncond = torch.from_numpy(eps[:1]), torch.from_numpy(eps[1:])
            x = scheduler.step(uncond + guidance_scale * (cond - uncond), t, x, generator=generator).prev_sample
            if progress is not None:
                progress((i + 1) / steps)
        return (x[0] > 0).to(torch.uint8).numpy()
