"""Floor plan app, v2: area and rooms in; up to four checked floor plans with walls, doors, windows a 3D model and a CAD
drawing out; opens a plan in AutoCAD (or another CAD program) and Blender when they are installed.

    python app_v2.py                 # http://127.0.0.1:7861
    python app_v2.py --share         # also a temporary public link

The model (src/v2) draws room shapes, src/v2/build.py turns them into a building, and every plan is checked. If a plan
fails a check, another one is drawn, up to 32 times. Ask for a number of rooms, or choose which rooms. With weights trained on
outlines (src.v2.train --outline), the plans can fill a building outline from a .dxf file. Version 1 (pixels) is still in app.py.

Needs data/processed/v2/floors.jsonl (python -m src.v2.data) and the trained weights (--ckpt). Outlines need their own weights
(--outline_ckpt); without them the upload is hidden.
"""

import argparse
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.draw import draw_plan, room_names
from src.v2.export import blender_program, cad_program, open_with, save_blend, save_dxf
from src.v2.mesh import save_glb
from src.v2.outline import OutlineError, read_outline, ring
from src.v2.request import MAX_TRIES, ROOMS_SHARE, inside_of, several
from src.v2.routes import HALL_ROOMS
from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler, load_model

warnings.filterwarnings("ignore", message=".*oriented_envelope")  # harmless: rooms that collapse to a line are rejected
ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / "outputs" / "v2" / "long80k_e9de381" / "step_080000.pt"
OUTLINE_CKPT = ROOT / "outputs" / "v2" / "outline40k_d3236f2" / "step_040000.pt"
FLOORS = ROOT / "data" / "processed" / "v2" / "floors.jsonl"
OUTPUT_DIR = ROOT / "outputs" / "app_v2"
AHEAD = 8        # plans drawn at the same time
WANT = 4         # plans to choose from
KEEP_RUNS = 20   # newest plans kept in outputs/app_v2
MAX_ROOMS = 18   # larger homes often fail every try (docs/v2_long80k_results.md)


class Planner:
    def __init__(self, ckpt: Path, device: str | None = None, outline_ckpt: Path = OUTLINE_CKPT):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(ckpt, self.device)
        self.filler = load_model(outline_ckpt, self.device) if outline_ckpt.exists() else None  # fills building outlines
        floors = load_floors(FLOORS, "train")
        self.lists = RoomProgramSampler(floors)
        self.chosen = ChosenRoomsSampler(self.lists)
        areas: dict[int, list[float]] = {}
        for f in floors:
            areas.setdefault(len(f["rooms"]), []).append(f["area_m2"])
        self.usual = {n: tuple(np.percentile(a, [5, 95]).round().astype(int)) for n, a in areas.items()}
        every = [f["area_m2"] for f in floors]
        self.area_range = (int(np.ceil(np.percentile(every, 0.5) / 5) * 5), int(np.floor(np.percentile(every, 99.5) / 5) * 5))

    def plans(self, area: float, rooms, seed: int, on_try=None, want: int = WANT, outer: Polygon | None = None) -> list[dict]:
        """`rooms` is a number, or the rooms to include, such as {"bedroom": 2, "bath": 1}. `outer` is a building to fill."""
        lists = self.chosen if isinstance(rooms, dict) else self.lists
        lists.rng = np.random.default_rng(seed)  # same seed, same plans
        return several(self.model if outer is None else self.filler, lists, area, rooms, want, seed=seed, device=self.device, on_try=on_try, ahead=AHEAD, outer=outer)

    def usual_area(self, rooms) -> tuple[int, int] | None:
        return self.chosen.usual_area(rooms) if isinstance(rooms, dict) else self.usual.get(rooms)


def checks_markdown(result: dict) -> str:
    plan, n = result["plan"], result["rooms"]
    doors, windows = len(plan["doors"]), len(plan["windows"])
    outside = len(plan["entrances"])
    rows = [("Number of rooms", f"{sum(r is not None for r in plan['rooms'])} of {n}"),
            ("Building outline", "exactly your drawing") if result.get("outer") else
            ("Inside area, without walls", f"{plan['area_m2']:.1f} m² of {result['area']:.0f} m²"),
            ("Every room can be reached", f"{doors} inside door{'s' * (doors != 1)}, {outside} outside door{'s' * (outside != 1)}"),
            *([("Front door, living room, every bedroom and a bathroom open from a hall", "yes")] if n >= HALL_ROOMS else []),
            *([("Halls, share of the home", f"{100 * plan['halls']:.0f} %" + (", more than usual" if plan["wide_hall"] else ""))] if n >= HALL_ROOMS else []),
            ("No main room behind a bathroom, closet or storage room", "yes"),
            ("Clear 70 cm path to every main room, bedroom and bathroom", "yes"),
            ("Window in every living room and bedroom", f"{windows} window{'s' * (windows != 1)}")]
    tries = "the first try" if result["tries"] == 1 else f"try {result['tries']}"
    title = f"All checks passed on {tries}" if not plan["wide_hall"] else f"Large hall: {MAX_TRIES} tries gave no plan with a smaller one"
    return "\n".join([f"### {title}", "", "| Check | Result |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows])


def room_table(result: dict) -> list[list]:
    rows = [[name, round(r.area, 1)] for name, r in zip(result["plan"].get("names") or room_names(result["groups"], result["plan"]), result["plan"]["rooms"])]
    return sorted(rows, key=lambda r: -r[1])


def outline_card(outer: Polygon, notes: list[str]) -> tuple[Image.Image, str]:
    """A picture of an uploaded outline and what was read, so a wrong drawing is noticed before anything is drawn."""
    x0, y0, x1, y1 = outer.bounds
    s = 4 * min(300 / (x1 - x0), 130 / (y1 - y0))
    img = Image.new("RGB", (4 * 320, 4 * 150), "white")
    ImageDraw.Draw(img).polygon([(640 + s * x, 300 + s * y) for x, y in ring(outer)], fill="#dbe7f5", outline="#3a3f47", width=14)
    text = f"**{x1 - x0:.2f} × {y1 - y0:.2f} m**, {ROOMS_SHARE * inside_of(outer).area:.0f} m² for rooms"
    return img.resize((640, 300), Image.LANCZOS), "\n\n".join([text, *notes])


def make(planner: Planner, area: float | None, rooms, seed, on_try=None, outer: Polygon | None = None) -> dict:
    """Everything the page shows for one request: {"plans": [one dict per plan], "text", "status"}."""
    rooms = rooms if isinstance(rooms, dict) else int(rooms)
    seed = int(seed or np.random.default_rng().integers(1, 1_000_000))  # the page turns an empty seed field into 0
    start = time.monotonic()
    if outer is not None:
        area = ROOMS_SHARE * inside_of(outer).area
    try:
        results = planner.plans(float(area), rooms, seed, on_try, outer=outer)
    except ValueError as e:  # a combination that cannot be drawn
        return {"plans": [], "text": f"### Please change the rooms\n\n{str(e)[:1].upper()}{str(e)[1:]}.", "status": ""}
    status = f"Seed {seed}, {time.monotonic() - start:.1f} s on {planner.device}"
    low, high = planner.usual_area(rooms) or (area, area)
    what = "homes with rooms like these" if isinstance(rooms, dict) else f"homes with {rooms} room{'s' * (rooms != 1)}"
    note = "" if low <= area <= high else f"\n\n{area:.0f} m² is unusual: most {what} in the data have {low} to {high} m²."
    if not results:
        return {"plans": [], "status": status, "text": f"### No plan passed every check in {MAX_TRIES} tries\n\nPress the button again, "
                                                       f"or change {'the area or ' if outer is None else ''}the rooms.{note}"}
    out = OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S-%f}-seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for old in sorted(p for p in OUTPUT_DIR.iterdir() if p.is_dir())[:-KEEP_RUNS]:
        shutil.rmtree(old)
    plans = []
    for k, r in enumerate(results, 1):
        r["outer"] = outer is not None
        image, glb, dxf = (out / f"plan_{k}.{kind}" for kind in ("png", "glb", "dxf"))
        draw_plan(r["plan"], r["groups"]).save(image)
        save_glb(r["plan"], r["groups"], glb)
        save_dxf(r["plan"], r["groups"], dxf)
        plans.append({"image": str(image), "glb": str(glb), "checks": checks_markdown(r) + note, "rooms": room_table(r), "files": [str(image), str(glb), str(dxf)],
                      "blend": str(out / f"plan_{k}.blend"), "make": (r["plan"], r["groups"])})
    return {"plans": plans, "text": "", "status": status}


def add_blend(p: dict) -> dict:
    """The plan with its Blender file. Blender needs a few seconds, so the file is only made when someone asks for it."""
    if p["blend"] not in p["files"]:
        save_blend(*p["make"], Path(p["blend"]))
        p["files"] = [*p["files"], p["blend"]]
    return p


EXTRAS = {"Dining room": "dining", "Utility room": "utility", "Garage": "garage"}
BY_NUMBER, BY_ROOM = "Number of rooms", "Choose the rooms"


# With fewer than WANT plans, Gradio makes the pictures larger than the row and cuts them off: always leave room for WANT.
CSS = f"#plans .grid-container {{ grid-template-columns: repeat({WANT}, minmax(0, 1fr)) !important; }}"


def build_demo(planner: Planner, local: bool = True) -> gr.Blocks:
    """`local`: only people on this computer can open the page, so its buttons may start programs here (never with --share)."""
    cad, blender = cad_program() if local else None, blender_program()
    low, high = planner.area_range
    limit = ChosenRoomsSampler.CHOICES
    fills = planner.filler is not None
    with gr.Blocks(title="Floor plan generator") as demo:
        gr.Markdown("# Floor plan generator\nSay what you need and compare up to four plans. Every plan is checked, and redrawn if it fails a check.")
        made, at, building = gr.State([]), gr.State(0), gr.State(None)
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                with gr.Accordion("Fill a building outline from a CAD drawing", open=False, visible=fills):
                    upload = gr.File(label="The outside of the building (.dxf)", file_types=[".dxf"], height=120)
                    card = gr.Image(show_label=False, interactive=False, visible=False, height=150)
                    read = gr.Markdown("Draw it as one closed line, on a layer called OUTLINE if the drawing has more in it. Right angles only.")
                area = gr.Slider(low, high, value=80, step=1, label="Inside area (m²)")
                mode = gr.Radio([BY_ROOM, BY_NUMBER], value=BY_ROOM, show_label=False, container=False)
                with gr.Group() as pick:
                    beds, baths, closets, storage = (gr.Slider(*limit[k], value=v, step=1, label=t) for k, v, t in (
                        ("bedroom", 2, "Bedrooms"), ("bath", 1, "Bathrooms and toilets"), ("closet", 1, "Closets"), ("storage", 0, "Storage rooms")))
                    extras = gr.CheckboxGroup(list(EXTRAS), label="Also add", info="A living room, a kitchen and a hall are always included")
                with gr.Group(visible=False) as count:
                    rooms = gr.Slider(1, MAX_ROOMS, value=8, step=1, label="Number of rooms", info="Halls, bathrooms and closets count as rooms")
                with gr.Accordion("Repeat a result", open=False):
                    seed = gr.Number(value=None, precision=0, label="Seed", info="Leave empty or 0 for new plans each time")
                button = gr.Button("Draw plans", variant="primary")
                checks = gr.Markdown()
                table = gr.Dataframe(headers=["Room", "m²"], datatype=["str", "number"], interactive=False, label="Rooms", visible=False)
                status = gr.Markdown()
            with gr.Column(scale=2, min_width=480):
                gallery = gr.Gallery(label="Plans that passed every check: click one to open it", columns=WANT, rows=1, height=230, object_fit="contain",
                                     allow_preview=False, interactive=False, visible=False, elem_id="plans")
                image = gr.Image(type="filepath", interactive=False, label="Floor plan", height=600)
                # not in a second tab: the 3D viewer stays blank when its tab is opened while the model is arriving
                model3d = gr.Model3D(label="3D model (drag to turn, scroll to zoom)", clear_color=(0.96, 0.96, 0.97, 1.0), height=520,
                                     camera_position=(90, 28, None))
                files = gr.Files(label="Downloads: picture (.png), 3D model (.glb), CAD drawing (.dxf)", interactive=False, visible=False)
                with gr.Row(visible=False) as programs:
                    to_cad = gr.Button(f"Open in {Path(cad).stem}" if cad else "Open in AutoCAD", visible=cad is not None)
                    to_blender = gr.Button("Open in Blender" if local else "Make a Blender file", visible=blender is not None)
                said = gr.Markdown()
        shown = [image, model3d, checks, table, files, programs, said, at]

        def show(plans: list[dict], k: int, text: str = ""):
            if not plans:
                return None, None, text, gr.update(visible=False), gr.update(value=None, visible=False), gr.update(visible=False), "", 0
            p = plans[k]
            return p["image"], p["glb"], p["checks"], gr.update(value=p["rooms"], visible=True), gr.update(value=p["files"], visible=True), gr.update(visible=True), "", k

        def take(file):
            if not file:
                return None, gr.update(value=None, visible=False), "No drawing: the plans get the area you choose.", gr.update(visible=True)
            try:
                outer, notes = read_outline(Path(file))
            except OutlineError as e:
                return None, gr.update(value=None, visible=False), f"**Not used:** {e}", gr.update(visible=True)
            picture, text = outline_card(outer, notes)
            return ring(outer).tolist(), gr.update(value=picture, visible=True), text, gr.update(visible=False)

        def run(area_m2, how, n_beds, n_baths, n_closets, n_storage, more, room_count, seed_value, corners, progress=gr.Progress()):
            wish = {"bedroom": int(n_beds), "bath": int(n_baths), "closet": int(n_closets), "storage": int(n_storage)} | {EXTRAS[x]: 1 for x in more}
            r = make(planner, area_m2, wish if how == BY_ROOM else room_count, seed_value,
                     lambda t, found: progress((t - 1) / MAX_TRIES, desc=f"{found} of {WANT} plans found, drawing tries {t} to {t + AHEAD - 1} of up to {MAX_TRIES}"),
                     Polygon(corners) if corners else None)
            pictures = [(p["image"], f"Plan {k}") for k, p in enumerate(r["plans"], 1)]
            return (r["plans"], gr.update(value=pictures, visible=len(pictures) > 0, selected_index=0 if pictures else None), f"<sub>{r['status']}</sub>",
                    *show(r["plans"], 0, r["text"]))

        def choose(plans, event: gr.SelectData):
            return show(plans, event.index)

        def open_cad(plans, k):
            try:
                open_with(cad, Path(next(f for f in plans[k]["files"] if f.endswith(".dxf"))))
            except (OSError, subprocess.SubprocessError) as e:
                return f"{Path(cad).stem} could not open the drawing ({e}). You can download the .dxf file and open it yourself."
            return f"Opened plan {k + 1} in {Path(cad).stem}."

        def open_blender(plans, k):
            try:
                p = add_blend(plans[k])
                if local:
                    open_with(blender, Path(p["blend"]))
            except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                return plans, gr.update(), f"That did not work: {e}"
            return plans, gr.update(value=p["files"]), f"Opened plan {k + 1} in Blender." if local else "The Blender file is in the downloads."

        upload.change(take, upload, [building, card, read, area])
        mode.change(lambda how: (gr.update(visible=how == BY_ROOM), gr.update(visible=how == BY_NUMBER)), mode, [pick, count])
        button.click(run, [area, mode, beds, baths, closets, storage, extras, rooms, seed, building], [made, gallery, status, *shown])
        gallery.select(choose, made, shown)
        to_cad.click(open_cad, [made, at], said)
        to_blender.click(open_blender, [made, at], [made, files, said])
    return demo


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--outline_ckpt", type=Path, default=OUTLINE_CKPT, help="weights that fill a building outline")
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
    planner = Planner(args.ckpt, args.device, args.outline_ckpt)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"ready on {planner.device}")
    build_demo(planner, local=not args.share).launch(server_name="127.0.0.1", server_port=args.port, share=args.share, allowed_paths=[str(OUTPUT_DIR)],
                                                         max_file_size="10mb", css=CSS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
