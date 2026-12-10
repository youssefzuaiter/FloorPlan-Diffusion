"""Gradio app: area and room count in; floor plan, validation, and 3D model out.

    python app.py                                      # ONNX export of the trained model (outputs/baseline/onnx)
    python app.py --onnx-dir outputs/untrained/onnx    # pipeline test with the untrained export (output is noise)

Generate runs the FP16 ONNX U-Net with classifier-free guidance (src/models/onnx_inference.py),
then shows the 2D plan (walls grey, rooms green, doors/windows orange), the DesignValidator
results, and the walls extruded to a 2.8 m .obj in a 3D viewer. Create the export with
`python -m src.models.export_onnx`.
"""

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from src.data.download_cubicasa import PROJECT_ROOT
from src.models.generate import render
from src.models.onnx_inference import OnnxFloorPlanSampler
from src.utils.mesh_generator import build_wall_mesh
from src.utils.topology import find_rooms
from src.utils.validator import DesignValidator

DEFAULT_ONNX_DIR = PROJECT_ROOT / "outputs" / "baseline" / "onnx"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "app"
MAX_LISTED_VIOLATIONS = 15
KEEP_RUNS = 20  # newest generations kept in outputs/app; older folders are deleted


def validation_markdown(validator: DesignValidator) -> str:
    """Overall verdict, a pass/fail row per check, and the violations themselves."""
    checks = [
        ("Topology: every room reachable", validator.check_topology()),
        (f"Code compliance: ≥ {validator.min_habitable_rooms} habitable room(s) of {validator.min_room_area_m2:g} m²",
         validator.check_code_compliance()),
        (f"Structure: spans ≤ {validator.max_span_m:g} m", validator.check_structural_feasibility()),
    ]
    violations = [v for _, found in checks for v in found]
    lines = ["### ✅ VALID" if not violations else f"### ❌ INVALID: {len(violations)} violation(s)", "",
             "| Check | Result |", "|---|---|"]
    lines += [f"| {name} | {'✅ Pass' if not found else f'❌ Fail ({len(found)})'} |" for name, found in checks]
    if violations:
        lines += [""] + [f"- {v}" for v in violations[:MAX_LISTED_VIOLATIONS]]
        if len(violations) > MAX_LISTED_VIOLATIONS:
            lines.append(f"- … and {len(violations) - MAX_LISTED_VIOLATIONS} more")
    lines += ["", "<sub>The plan has no room types, so the 8 m² minimum is checked per plan (enough rooms reach it), "
                  "not per room: baths, WCs and closets are smaller (see project_plan.md, Phase 5).</sub>"]
    return "\n".join(lines)


def generate_plan(sampler: OnnxFloorPlanSampler, area_m2: float, room_count: int, guidance_scale: float,
                  steps: int, seed: int, progress=None):
    """Sample one plan and build everything the UI shows. Returns (image, validation md, obj path, summary md)."""
    start = time.monotonic()
    mask = sampler.sample(area_m2, int(room_count), guidance_scale, int(steps), int(seed), progress)
    elapsed = time.monotonic() - start

    cm_per_px = sampler.model_config["cm_per_px"]
    rooms = find_rooms(mask, cm_per_px)
    image = np.asarray(Image.fromarray(render(mask)).resize((512, 512), Image.NEAREST))
    validation = validation_markdown(DesignValidator(mask, cm_per_px))

    out_dir = OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S-%f}-seed{int(seed)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in sorted(p for p in OUTPUT_DIR.iterdir() if p.is_dir())[:-KEEP_RUNS]:
        shutil.rmtree(old)
    Image.fromarray(image).save(out_dir / "plan.png")
    try:
        obj_path = out_dir / "plan.obj"
        build_wall_mesh(mask, cm_per_px, floor=True).export(obj_path)
        obj = str(obj_path)
    except ValueError:  # no wall pixels to extrude
        obj = None

    summary = (f"**Asked:** {area_m2:.0f} m², {int(room_count)} rooms · "
               f"**Got:** {sum(r.area_m2 for r in rooms):.0f} m², {len(rooms)} rooms · "
               f"{int(steps)} steps in {elapsed:.1f} s on {sampler.provider.removesuffix('ExecutionProvider')}")
    return image, validation, obj, summary


def build_demo(sampler: OnnxFloorPlanSampler) -> gr.Blocks:
    bounds = sampler.area_bounds
    info = sampler.export_info
    with gr.Blocks(title="Floor Plan Diffusion") as demo:
        gr.Markdown("# Floor Plan Diffusion\nConstraint-conditioned floor plans (CubiCasa5K, 10 cm per pixel).")
        if info.get("trained_steps", 0) == 0:
            gr.Markdown("> ⚠️ **Untrained model.** This export comes from randomly initialized weights, so plans "
                        "are noise. It only tests the pipeline. Train, then run `python -m src.models.export_onnx`.")
        else:
            gr.Markdown(f"<sub>Weights: `{info['source_weights']}` ({info['trained_steps']:,} training steps)</sub>")
        with gr.Row():
            with gr.Column(scale=1):
                area = gr.Slider(max(10, round(bounds.low)), round(bounds.high), value=70, step=1, label="Area (m²)")
                rooms = gr.Slider(1, 30, value=6, step=1, label="Room count")
                with gr.Accordion("Sampling", open=False):
                    guidance = gr.Slider(0, 15, value=7.5, step=0.5, label="Guidance scale")
                    steps = gr.Slider(10, 100, value=50, step=5, label="DDIM steps")
                    seed = gr.Number(value=0, precision=0, label="Seed")
                button = gr.Button("Generate", variant="primary")
                summary = gr.Markdown()
                validation = gr.Markdown(label="Validation")
            with gr.Column(scale=2):
                plan = gr.Image(label="2D floor plan (walls grey, rooms green, doors/windows orange)", type="numpy",
                                interactive=False, height=512)
                model3d = gr.Model3D(label="3D model (.obj, walls 2.8 m)", clear_color=(0.95, 0.95, 0.95, 1.0), height=480)

        def run(area_m2, room_count, guidance_scale, n_steps, seed_value, progress=gr.Progress()):
            image, report, obj, text = generate_plan(sampler, area_m2, room_count, guidance_scale, n_steps,
                                                     seed_value, lambda f: progress(f, desc="Denoising"))
            return image, report, obj, text

        button.click(run, [area, rooms, guidance, steps, seed], [plan, validation, model3d, summary])
    return demo


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    p.add_argument("--provider", default="auto", choices=("auto", "coreml", "cuda", "cpu"))
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="also create a temporary public Gradio link (72 h)")
    args = p.parse_args(argv)

    if not (args.onnx_dir / "model_fp16.onnx").exists():
        print(f"no ONNX export in {args.onnx_dir}. Export the trained model with:\n"
              f"    python -m src.models.export_onnx\n"
              f"or test the pipeline with an untrained one:\n"
              f"    python -m src.models.export_onnx --untrained && python app.py --onnx-dir outputs/untrained/onnx")
        return 1
    print(f"loading {args.onnx_dir / 'model_fp16.onnx'} …")
    sampler = OnnxFloorPlanSampler(args.onnx_dir, args.provider)
    print(f"ready on {sampler.provider}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    build_demo(sampler).launch(server_name="127.0.0.1", server_port=args.port, share=args.share, allowed_paths=[str(OUTPUT_DIR)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
