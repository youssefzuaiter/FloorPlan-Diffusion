"""Export the trained U-Net to ONNX in FP16 for fast inference (used by app.py).

    python -m src.models.export_onnx                                  # EMA weights of outputs/baseline
    python -m src.models.export_onnx --weights outputs/baseline/checkpoint-20000 --benchmark
    python -m src.models.export_onnx --untrained --out-dir outputs/untrained/onnx   # pipeline test only

1. Load the PyTorch model (EMA weights by default) and trace it to ONNX (opset 17, TorchScript
   exporter) with a fixed batch of 2, which is one CFG step: constraints + null tokens. Core ML
   needs static input shapes.
2. Convert weights and activations to FP16 with onnxconverter-common, keeping float32 inputs and
   outputs. The converter retypes the outputs of the model's own float32 Casts (timestep
   embedding, attention scale) to float16 but leaves their target type at float32, which
   onnxruntime rejects; those Casts are retargeted to float16.
3. Check the FP16 graph against PyTorch on a random input (CPU provider); fail if the largest
   difference exceeds 2% of the output's range.
4. With --benchmark, time a full 50-step CFG sampling run against the 30 s target.

Speed comes mostly from the execution provider, not from FP16 alone. On an M2, FP16 on the CPU is
only ~5% faster than FP32 (4.35 vs 4.59 s per step); Core ML on the GPU runs the FP16 graph at
0.27 s per step (see onnx_inference.py).

Written to --out-dir: model_fp16.onnx (~124 MB), model_config.json, export_info.json.
"""

import argparse
import csv
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto
from onnxconverter_common import float16

from src.data.download_cubicasa import PROJECT_ROOT
from src.data.svg_parser import CM_PER_PX, IMAGE_SIZE
from src.models.generate import load_model
from src.models.unet import BLOCK_OUT_CHANNELS, FloorPlanUNet

DEFAULT_RUN = PROJECT_ROOT / "outputs" / "baseline"
INPUT_NAMES = ["sample", "timestep", "constraints", "drop"]
MAX_RELATIVE_ERROR = 0.02


def example_inputs(image_size: int = IMAGE_SIZE, seed: int = 0) -> tuple[torch.Tensor, ...]:
    """One CFG step: the same noisy sample twice, row 0 with constraints, row 1 with null tokens."""
    g = torch.Generator().manual_seed(seed)
    sample = torch.randn(1, 3, image_size, image_size, generator=g).repeat(2, 1, 1, 1)
    return (
        sample,
        torch.tensor([500, 500]),
        torch.tensor([[0.5, 6.0], [0.5, 6.0]]),
        torch.tensor([[False, False], [True, True]]),
    )


def to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """FP16 weights/activations with float32 inputs/outputs; fixes the converter's Cast targets."""
    float_casts = {
        n.name for n in model.graph.node
        if n.op_type == "Cast" and any(a.name == "to" and a.i == TensorProto.FLOAT for a in n.attribute)
    }
    converted = float16.convert_float_to_float16(model, keep_io_types=True)
    for node in converted.graph.node:
        if node.name in float_casts:  # casts the converter inserted itself are left alone
            for a in node.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT:
                    a.i = TensorProto.FLOAT16
    return converted


def export(model: FloorPlanUNet, out_path: Path, image_size: int = IMAGE_SIZE) -> Path:
    """Trace the model to ONNX, convert it to FP16, and save it to out_path."""
    model = model.eval().cpu()
    with tempfile.TemporaryDirectory() as d:
        fp32_path = Path(d) / "model_fp32.onnx"
        torch.onnx.export(
            model, example_inputs(image_size), str(fp32_path), dynamo=False, opset_version=17,
            input_names=INPUT_NAMES, output_names=["noise"],
        )
        fp16 = to_fp16(onnx.load(str(fp32_path)))
    onnx.checker.check_model(fp16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fp16, str(out_path))
    return out_path


def check_against_torch(model: FloorPlanUNet, onnx_path: Path, image_size: int = IMAGE_SIZE) -> dict:
    """Largest absolute difference between the ONNX (CPU) and PyTorch outputs on a random step."""
    from src.models.onnx_inference import make_session

    inputs = example_inputs(image_size, seed=1)
    with torch.no_grad():
        reference = model.eval().cpu()(*inputs).numpy()
    session = make_session(onnx_path, "cpu")
    output = session.run(None, {name: t.numpy() for name, t in zip(INPUT_NAMES, inputs)})[0]
    max_abs = float(np.abs(output - reference).max())
    scale = float(np.abs(reference).max())
    return {"max_abs_diff": max_abs, "output_scale": scale, "relative": max_abs / max(scale, 1e-6)}


def trained_steps(weights: Path, run_dir: Path) -> int:
    """Training step of the weights: from checkpoint-<step>/, or the last train_log.csv row for final/."""
    if weights.is_dir() and weights.name.startswith("checkpoint-"):
        return int(weights.name.removeprefix("checkpoint-"))
    with open(run_dir / "train_log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return int(rows[-1]["step"]) if rows else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument("--weights", type=Path, help="final/*.pt or checkpoint-<step>/ (default: <run-dir>/final/model_ema.pt)")
    p.add_argument("--no-ema", action="store_true", help="with a checkpoint folder: export the raw instead of the EMA weights")
    p.add_argument("--untrained", action="store_true",
                   help="export a randomly initialized model to test the pipeline (its samples are noise)")
    p.add_argument("--out-dir", type=Path, help="default: <run-dir>/onnx")
    p.add_argument("--benchmark", action="store_true", help="time a 50-step CFG sampling run")
    p.add_argument("--provider", default="auto", choices=("auto", "coreml", "cuda", "cpu"), help="for --benchmark")
    args = p.parse_args(argv)

    if args.untrained:
        from src.data.dataset import CubiCasaDataset  # area bounds must match what training would use

        torch.manual_seed(0)
        model = FloorPlanUNet()
        bounds = CubiCasaDataset("train").area_bounds
        model_config = {"block_out_channels": list(BLOCK_OUT_CHANNELS), "area_bounds_m2": [bounds.low, bounds.high],
                        "cm_per_px": CM_PER_PX, "image_size": IMAGE_SIZE}
        source, steps = "random initialization (untrained)", 0
        out_dir = args.out_dir or PROJECT_ROOT / "outputs" / "untrained" / "onnx"
    else:
        model_config = json.loads((args.run_dir / "model_config.json").read_text())
        weights = args.weights or args.run_dir / "final" / "model_ema.pt"
        model = load_model(weights, model_config, ema=not args.no_ema)
        source, steps = str(weights), trained_steps(weights, args.run_dir)
        out_dir = args.out_dir or args.run_dir / "onnx"

    t = time.monotonic()
    onnx_path = export(model, out_dir / "model_fp16.onnx", model_config["image_size"])
    check = check_against_torch(model, onnx_path, model_config["image_size"])
    print(f"exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.0f} MB) in {time.monotonic() - t:.0f} s")
    print(f"FP16 vs PyTorch: max abs diff {check['max_abs_diff']:.3g} on outputs up to {check['output_scale']:.2f} "
          f"({check['relative']:.2%} of range)")

    (out_dir / "model_config.json").write_text(json.dumps(model_config, indent=2) + "\n")
    info = {
        "source_weights": source, "trained_steps": steps, "precision": "fp16 (float32 inputs/outputs)",
        "batch": "2 = one CFG step (constraints, null tokens)", "opset": 17, "check_vs_torch": check,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "export_info.json").write_text(json.dumps(info, indent=2) + "\n")
    if check["relative"] > MAX_RELATIVE_ERROR:
        print(f"FAILED: FP16 error is above {MAX_RELATIVE_ERROR:.0%} of the output range")
        return 1
    if steps == 0:
        print("note: untrained weights; samples from this export are noise")

    if args.benchmark:
        from src.models.onnx_inference import OnnxFloorPlanSampler

        t = time.monotonic()
        sampler = OnnxFloorPlanSampler(out_dir, args.provider)
        load = time.monotonic() - t
        t = time.monotonic()
        sampler.sample(70.0, 6, steps=50)
        total = time.monotonic() - t
        verdict = "under" if total < 30 else "OVER"
        print(f"benchmark on {sampler.provider}: session {load:.0f} s, 50-step CFG sample {total:.1f} s ({verdict} the 30 s target)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
