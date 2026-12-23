"""Floor plan app, v2: area and number of rooms in; a checked floor plan with walls, doors, windows and a 3D model out.

    python app_v2.py                 # http://127.0.0.1:7861
    python app_v2.py --share         # also a temporary public link

The model (src/v2) draws room shapes, src/v2/build.py turns them into a building, and every plan is checked. If a plan
fails a check, another one is drawn, up to 32 times. Version 1 (pixels) is still in app.py.

Needs data/processed/v2/floors.jsonl (python -m src.v2.data) and the trained weights (--ckpt).
"""

import argparse
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.draw import draw_plan, room_names
from src.v2.mesh import save_glb
from src.v2.request import MAX_TRIES, fulfil
from src.v2.routes import HALL_ROOMS
from src.v2.sample import RoomProgramSampler, load_model

warnings.filterwarnings("ignore", message=".*oriented_envelope")  # harmless: rooms that collapse to a line are rejected
ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / "outputs" / "v2" / "long80k_e9de381" / "step_080000.pt"
FLOORS = ROOT / "data" / "processed" / "v2" / "floors.jsonl"
OUTPUT_DIR = ROOT / "outputs" / "app_v2"
AHEAD = 8        # plans drawn at the same time
KEEP_RUNS = 20   # newest plans kept in outputs/app_v2
MAX_ROOMS = 18   # larger homes often fail every try (docs/v2_long80k_results.md)


class Planner:
    def __init__(self, ckpt: Path, device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(ckpt, self.device)
        floors = load_floors(FLOORS, "train")
        self.lists = RoomProgramSampler(floors)
        areas: dict[int, list[float]] = {}
        for f in floors:
            areas.setdefault(len(f["rooms"]), []).append(f["area_m2"])
        self.usual = {n: tuple(np.percentile(a, [5, 95]).round().astype(int)) for n, a in areas.items()}
        every = [f["area_m2"] for f in floors]
        self.area_range = (int(np.ceil(np.percentile(every, 0.5) / 5) * 5), int(np.floor(np.percentile(every, 99.5) / 5) * 5))

    def plan(self, area: float, rooms: int, seed: int, on_try=None) -> dict:
        self.lists.rng = np.random.default_rng(seed)  # same seed, same plan
        return fulfil(self.model, [(area, rooms)], self.lists, seed=seed, device=self.device, on_try=on_try, ahead=AHEAD)[0]


def checks_markdown(result: dict) -> str:
    plan, n = result["plan"], result["rooms"]
    doors, windows = len(plan["doors"]), len(plan["windows"])
    outside = len(plan["entrances"])
    rows = [("Number of rooms", f"{sum(r is not None for r in plan['rooms'])} of {n}"),
            ("Inside area, without walls", f"{plan['area_m2']:.1f} m² of {result['area']:.0f} m²"),
            ("Every room can be reached", f"{doors} inside door{'s' * (doors != 1)}, {outside} outside door{'s' * (outside != 1)}"),
            *([("Front door, living room, every bedroom and a bathroom open from a hall", "yes")] if n >= HALL_ROOMS else []),
            ("No main room behind a bathroom, closet or storage room", "yes"),
            ("Clear 70 cm path to every main room, bedroom and bathroom", "yes"),
            ("Window in every living room and bedroom", f"{windows} window{'s' * (windows != 1)}")]
    tries = "the first try" if result["tries"] == 1 else f"try {result['tries']}"
    return "\n".join([f"### All checks passed on {tries}", "", "| Check | Result |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows])


def room_table(result: dict) -> list[list]:
    rows = [[name, round(r.area, 1)] for name, r in zip(result["plan"].get("names") or room_names(result["groups"], result["plan"]), result["plan"]["rooms"])]
    return sorted(rows, key=lambda r: -r[1])


def make(planner: Planner, area: float, rooms: int, seed, on_try=None) -> dict:
    """Everything the page shows for one request."""
    rooms = int(rooms)
    seed = int(np.random.default_rng().integers(1, 1_000_000)) if seed in (None, "") else int(seed)
    start = time.monotonic()
    result = planner.plan(float(area), rooms, seed, on_try)
    took = time.monotonic() - start
    low, high = planner.usual.get(rooms, (None, None))
    note = "" if low is None or low <= area <= high else \
        f"\n\n{area:.0f} m² is unusual for {rooms} room{'s' * (rooms != 1)}: most such homes in the data have {low} to {high} m²."
    if result["plan"] is None:
        text = (f"### No plan passed every check in {MAX_TRIES} tries\n\nPress the button again, or change the area or the "
                f"number of rooms.{note}")
        return {"image": None, "glb": None, "checks": text, "rooms": [], "status": f"Seed {seed}, {took:.1f} s", "files": []}
    out = OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S-%f}-seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for old in sorted(p for p in OUTPUT_DIR.iterdir() if p.is_dir())[:-KEEP_RUNS]:
        shutil.rmtree(old)
    image = draw_plan(result["plan"], result["groups"])
    image.save(out / "plan.png")
    glb = save_glb(result["plan"], result["groups"], out / "plan.glb")
    return {"image": str(out / "plan.png"), "glb": str(glb), "checks": checks_markdown(result) + note, "rooms": room_table(result),
            "status": f"Seed {seed}, {took:.1f} s on {planner.device}", "files": [str(out / "plan.png"), str(glb)]}


def build_demo(planner: Planner) -> gr.Blocks:
    low, high = planner.area_range
    with gr.Blocks(title="Floor plan generator") as demo:
        gr.Markdown("# Floor plan generator\nChoose the area and the number of rooms. Every plan is checked, and redrawn if it fails a check.")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                area = gr.Slider(low, high, value=80, step=1, label="Inside area (m²)")
                rooms = gr.Slider(1, MAX_ROOMS, value=8, step=1, label="Number of rooms", info="Halls, bathrooms and closets count as rooms")
                with gr.Accordion("Repeat a plan", open=False):
                    seed = gr.Number(value=None, precision=0, label="Seed", info="Leave empty for a new plan each time")
                button = gr.Button("Draw a plan", variant="primary")
                checks = gr.Markdown()
                table = gr.Dataframe(headers=["Room", "m²"], datatype=["str", "number"], interactive=False, label="Rooms", visible=False)
                status = gr.Markdown()
            with gr.Column(scale=2, min_width=480):
                image = gr.Image(type="filepath", interactive=False, label="Floor plan", height=600)
                # not in a second tab: the 3D viewer stays blank when its tab is opened while the model is arriving
                model3d = gr.Model3D(label="3D model (drag to turn, scroll to zoom)", clear_color=(0.96, 0.96, 0.97, 1.0), height=520,
                                     camera_position=(90, 28, None))
                files = gr.Files(label="Downloads: drawing (.png) and 3D model (.glb)", interactive=False, visible=False)

        def run(area_m2, room_count, seed_value, progress=gr.Progress()):
            r = make(planner, area_m2, room_count, seed_value,
                     lambda t: progress((t - 1) / MAX_TRIES, desc=f"Drawing, tries {t} to {t + AHEAD - 1} of up to {MAX_TRIES}"))
            found = bool(r["files"])
            return (r["image"], r["glb"], r["checks"], gr.update(value=r["rooms"], visible=found), f"<sub>{r['status']}</sub>",
                    gr.update(value=r["files"] or None, visible=found))

        button.click(run, [area, rooms, seed], [image, model3d, checks, table, status, files])
    return demo


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"))
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--share", action="store_true", help="also create a temporary public Gradio link")
    args = p.parse_args(argv)
    if not args.ckpt.exists():
        print(f"no weights at {args.ckpt}; pass --ckpt path/to/step_080000.pt")
        return 1
    if not FLOORS.exists():
        print(f"no training floors at {FLOORS}; build them with: python -m src.v2.data")
        return 1
    planner = Planner(args.ckpt, args.device)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"ready on {planner.device}")
    build_demo(planner).launch(server_name="127.0.0.1", server_port=args.port, share=args.share, allowed_paths=[str(OUTPUT_DIR)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
