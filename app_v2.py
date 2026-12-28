"""Floor plan app, v2: area and rooms in; up to four checked floor plans with walls, doors, windows, a 3D model and a CAD
drawing out; opens a plan in AutoCAD (or another CAD program) and Blender when they are installed.

    python app_v2.py                 # http://127.0.0.1:7861
    python app_v2.py --share         # also a temporary public link

The model (src/v2) draws room shapes, src/v2/build.py turns them into a building, and every plan is checked. If a plan
fails a check, another one is drawn, up to 32 times. Ask for a number of rooms, or choose which rooms. With weights trained on
outlines (src.v2.train --outline), the plans can fill a building outline, drawn on the page or from a .dxf file; with weights
trained to keep rooms (--keep), some rooms of such a plan can stay while the others are drawn again. With Ollama on this computer, the
form can be filled in from any description; without it, short ones such as "3+1, 110 m²" still work. Version 1 (pixels) is still in app.py.

The easiest start is python3 start.py, which also installs what is needed. The trained weights are downloaded on the first start, unless there
are some trained on this computer (outputs/v2, or --ckpt, --outline_ckpt and --keep_ckpt).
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
from shapely.geometry import Polygon

from src.v2 import page, saved, weights, words
from src.v2.adjust import improve
from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.draw import draw_plan, frame, room_names
from src.v2.export import blender_program, cad_program, open_with, save_blend, save_dxf
from src.v2.furnish import faults, furnish, in_words
from src.v2.mesh import save_glb
from src.v2.outline import OutlineError, drawn_outline, read_outline, ring
from src.v2.request import LONGER, ROOMS_SHARE, around, inside_of, several
from src.v2.routes import HALL_ROOMS
from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler, load_model
from src.v2.sheet import save_pdf

warnings.filterwarnings("ignore", message=".*oriented_envelope")  # harmless: rooms that collapse to a line are rejected
ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / "outputs" / "v2" / "long80k_e9de381" / "step_080000.pt"
OUTLINE_CKPT = ROOT / "outputs" / "v2" / "outline40k_d3236f2" / "step_040000.pt"
FLOORS = ROOT / "data" / "processed" / "v2" / "floors.jsonl"
OUTPUT_DIR = ROOT / "outputs" / "app_v2"
SAVED_DIR = ROOT / "outputs" / "saved_plans"
KEEP_CKPT = ROOT / "outputs" / "v2" / "keep40k-2_96b299a" / "step_040000.pt"
WEIGHTS_DIR = ROOT / "weights"  # what the first start fetches when there are no weights trained here (src/v2/weights.py)
AHEAD = 8        # plans drawn at the same time
WANT = 4         # plans to choose from
KEEP_RUNS = 20   # newest plans kept in outputs/app_v2
MAX_ROOMS = 18   # larger homes often fail every try (docs/v2_long80k_results.md)


def look(result: dict) -> int:
    """Puts the furniture in, and counts what is wrong with the plan."""
    result["furniture"] = furnish(result["plan"], result["groups"])
    return faults(result["furniture"])


class Planner:
    def __init__(self, ckpt: Path, device: str | None = None, outline_ckpt: Path = OUTLINE_CKPT, keep_ckpt: Path = KEEP_CKPT, floors: Path = FLOORS):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(ckpt, self.device)
        self.filler = load_model(outline_ckpt, self.device) if outline_ckpt.exists() else None  # fills building outlines
        self.keeper = load_model(keep_ckpt, self.device) if keep_ckpt.exists() else None  # draws rooms around rooms that stay
        floors = load_floors(floors, "train")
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
        return several(self.model if outer is None else self.filler, lists, area, rooms, want, seed=seed, device=self.device, on_try=on_try, ahead=AHEAD, outer=outer, faults=look, repair=improve)

    def redraw(self, done: dict, keep: list[int], seed: int, on_try=None, want: int = WANT - 1) -> list[dict]:
        """New plans in which the rooms `keep` of a finished plan stay as they are, and the outside of the building."""
        program, outer = around(done, keep)
        return several(self.keeper, None, None, None, want, seed=seed, device=self.device, on_try=on_try, ahead=AHEAD, outer=outer, program=program, faults=look, repair=improve)

    def usual_area(self, rooms) -> tuple[int, int] | None:
        return self.chosen.usual_area(rooms) if isinstance(rooms, dict) else self.usual.get(rooms)


def quality(furniture: dict) -> list[tuple[str, str]]:
    """What a plan that passed every check can still have wrong. "look at" gets no tick on the page."""
    poor, hit = len(furniture["missing"]), furniture["doors_hit"]
    dark = [("Kitchen with a window, or open to a room with one", "no: look at the kitchen")] if furniture["dark_kitchen"] else []
    dark += [("A shower without walking through a bedroom", "no: look at the bathrooms")] if furniture["shower_behind"] else []
    return [*dark, ("Rooms without space for what they need", f"{poor}: look at the red notes" if poor else "none"), ("Doors that hit each other", f"{hit}: look at the doors" if hit else "none"),
            ("Living room larger than every bedroom", "no: look at the sizes" if furniture["small_living"] else "yes")]


def checks(result: dict) -> list[tuple[str, str]]:
    """What was checked, and what came out."""
    plan, n = result["plan"], result["rooms"]
    doors, windows, outside, gates = len(plan["doors"]), len(plan["windows"]), len(plan["entrances"]), len(plan.get("gates", []))
    broken, names = result.get("broken", {}), plan.get("names") or room_names(result["groups"], plan)
    rule = lambda key, good: "no: look at " + ", ".join(names[i].lower() for i in broken[key]) if key in broken else good
    return [*(quality(result["furniture"]) if "furniture" in result else []), *([("The rooms you kept", f"{result['kept']}, unchanged")] if result.get("kept") else []),
            ("Number of rooms", f"{sum(r is not None for r in plan['rooms'])} of {n}"),
            ("Building outline", "exactly your drawing") if result.get("outer") else
            ("Inside area, without walls", f"{plan['area_m2']:.1f} of {result['area']:.0f} m²"),
            ("Every room can be reached", f"{doors} inside door{'s' * (doors != 1)}, {outside} outside" + (", 1 garage door" if gates == 1 else "")),
            *([("Front door, living room, every bedroom and a bathroom open from a hall", rule("hall", "yes"))] if n >= HALL_ROOMS else []),
            *([("Halls, share of the home", f"{100 * plan['halls']:.0f} %" + (", more than usual" if plan["wide_hall"] else ""))] if n >= HALL_ROOMS else []),
            ("No main room behind a bathroom, closet or storage room", rule("path", "yes")),
            ("Clear 70 cm path to every main room, bedroom and bathroom", rule("tight", "yes")),
            ("Window in every living room and bedroom", rule("dark", f"{windows} window{'s' * (windows != 1)}")),
            *([("Every room of a usual size", rule("size", ""))] if "size" in broken else [])]


def describe(result: dict, seed: int) -> dict:
    """Everything the page says about one plan (src/v2/page.py)."""
    plan, kinds = result["plan"], [GROUPS[g] for g in result["groups"]]
    names = plan.get("names") or room_names(result["groups"], plan)
    size = [round(r.area, 1) for r in plan["rooms"]]
    living = max((i for i, k in enumerate(kinds) if k == "living"), key=lambda i: size[i], default=None)
    beds = sorted((size[i] for i, k in enumerate(kinds) if k == "bedroom"), reverse=True)
    tries = "the first try" if result["tries"] == 1 else f"try {result['tries']}"
    halls = [("Halls", f"{100 * plan['halls']:.0f} %")] if len(kinds) >= HALL_ROOMS else []
    poor = "furniture" in result and faults(result["furniture"]) > 0
    broken = sum(map(len, result.get("broken", {}).values()))
    return {"title": f"Not a valid plan: it breaks {broken} rule{'s' * (broken != 1)}" if broken else f"Large hall: {LONGER} tries gave no plan with a smaller one" if plan["wide_hall"] else "Valid, but not everything is right" if poor else f"All checks passed on {tries}",
            "checks": checks(result), "rooms": sorted(((i, n, a, g) for i, (n, a, g) in enumerate(zip(names, size, result["groups"]))), key=lambda r: -r[2]),
            "facts": [("Inside area", f"{plan['area_m2']:.1f} m²"), ("Rooms", str(len(kinds))), *halls, ("Drawn on", f"try {result['tries']}"),
                      ("Rooms kept", str(result["kept"])) if result.get("kept") else ("Seed", str(seed))],
            "compare": (["Not valid"] if broken else []) + ([f"{names[living]} {size[living]:.1f} m²"] if living is not None else [])
                       + ([f"Bedroom{'s' * (len(beds) > 1)} {', '.join(f'{b:.1f}' for b in beds)} m²"] if beds else []),
            "fits": {i: in_words(result["furniture"]["items"], result["furniture"]["missing"], i) for i in range(len(names))} if "furniture" in result else {},
            "frame": frame(plan), "shapes": [np.round(r.exterior.coords, 3).tolist() for r in plan["rooms"]]}


def outline_text(outer: Polygon, notes: list[str]) -> str:
    """What was read from a drawing, so that a wrong one is noticed before anything is drawn."""
    x0, y0, x1, y1 = outer.bounds
    return "\n\n".join([f"**{x1 - x0:.2f} × {y1 - y0:.2f} m**, {ROOMS_SHARE * inside_of(outer).area:.0f} m² for rooms", *notes])


def make(planner: Planner, area: float | None, rooms, seed, on_try=None, outer: Polygon | None = None) -> dict:
    """Everything the page shows for one request: {"plans": [one dict per plan], "title", "text"}. No plans: title and text say why."""
    rooms = rooms if isinstance(rooms, dict) else int(rooms)
    seed = str(seed or "").strip()
    seed = int(seed) if seed.isdecimal() and int(seed) else int(np.random.default_rng().integers(1, 1_000_000))
    start = time.monotonic()
    if outer is not None:
        area = ROOMS_SHARE * inside_of(outer).area
    try:
        results = planner.plans(float(area), rooms, seed, on_try, outer=outer)
    except ValueError as e:  # a combination that cannot be drawn
        return {"plans": [], "title": "Please change the rooms", "text": f"{str(e)[:1].upper()}{str(e)[1:]}."}
    low, high = planner.usual_area(rooms) or (area, area)
    what = "homes with rooms like these" if isinstance(rooms, dict) else f"homes with {rooms} room{'s' * (rooms != 1)}"
    note = "" if low <= area <= high else f"{area:.0f} m² is unusual: most {what} in the data have {low} to {high} m²."
    if not results:
        return {"plans": [], "title": f"No plan passed every check in {LONGER} tries",
                "text": f"Press the button again, or change {'the area or ' if outer is None else ''}the rooms. {note}".strip()}
    if any("broken" in r for r in results):
        note = f"No plan passed every check in {LONGER} tries. These come closest. {note}".strip()
    plans = with_files(results, seed, outer, note)
    seconds = time.monotonic() - start  # the whole wait, with furniture and files
    return {"plans": plans, "title": f"{len(plans)} plan{'s' * (len(plans) != 1)} in {seconds:.0f} seconds", "text": ""}


def with_files(results: list[dict], seed: int, outer: Polygon | None, note: str = "") -> list[dict]:
    """Finished plans -> what the page needs of them, with furniture, pictures, drawings and models."""
    out = OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S-%f}-seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for old in sorted(p for p in OUTPUT_DIR.iterdir() if p.is_dir())[:-KEEP_RUNS]:
        shutil.rmtree(old)
    plans = []
    for k, r in enumerate(results, 1):
        r["outer"] = outer is not None
        if "furniture" not in r:
            look(r)
        r["plan"] = r["plan"] | {k: r["furniture"][k] for k in ("hung", "names")}  # the same doors and names in every file
        files = saved.paths(out, f"plan_{k}")
        for furnished in (True, False):
            pieces = r["furniture"]["items"] if furnished else None
            draw_plan(r["plan"], r["groups"], pieces).save(files[furnished]["image"])
            save_glb(r["plan"], r["groups"], Path(files[furnished]["glb"]), pieces)
            save_dxf(r["plan"], r["groups"], Path(files[furnished]["dxf"]), pieces)
            save_pdf(r["plan"], r["groups"], Path(files[furnished]["pdf"]), pieces,
                     [("Inside area", f"{r['plan']['area_m2']:.1f} m²"), ("Rooms", str(len(r["groups"]))), ("Seed", f"{seed}, plan {k}")])
        plans.append(describe(r, seed) | {"id": f"{out.name}-plan{k}", "files": files, "note": note, "fills": outer is not None, 
                                          "make": {"plan": r["plan"], "groups": r["groups"], "items": r["furniture"]["items"], "types": r.get("types"), "drawn": r.get("drawn"), "outer": outer}})
    return plans


def redraw(planner: Planner, p: dict, keep: list[int], on_try=None) -> list[dict]:
    """The plan, marked as the one before, and new ones with the same `keep` rooms. Only the old one: nothing was found."""
    done, seed = saved.parts(p), int(np.random.default_rng().integers(1, 1_000_000))
    results = [r | {"kept": len(keep)} for r in planner.redraw(done, keep, seed, on_try)]
    return [{k: v for k, v in p.items() if k != "saved"} | {"before": True, "make": done}, *(with_files(results, seed, done["outer"], p["note"]) if results else [])]


def add_blend(p: dict, furnished: bool = True) -> str:
    """The plan's Blender file. Blender needs a few seconds, so it is only made when someone asks for it."""
    path = Path(p["files"][furnished]["blend"])
    if not path.exists():
        done = saved.parts(p)
        save_blend(done["plan"], done["groups"], path, furniture=done["items"] if furnished else None)
    return str(path)


def name_of(program: str) -> str:
    """"/Applications/AutoCAD 2026.app" -> "AutoCAD"."""
    return Path(program).stem.rstrip("0123456789 ")


# kind: (label, lowest, highest, at the start)
ROOMS = {k: (label, *ChosenRoomsSampler.CHOICES[k], start) for k, label, start in (
    ("bedroom", "Bedrooms", 2), ("bath", "Bathrooms and toilets", 1), ("closet", "Closets", 1), ("storage", "Storage rooms", 0),
    ("dining", "Dining room", 0), ("utility", "Utility room", 0), ("garage", "Garage", 0))}
BY_AREA, BY_BUILDING = "By area", "From my building"
BY_ROOM, BY_NUMBER = "Choose the rooms", "Just a number"
ADD_IT = ("Draw your building first", "Click its corners on the grid, upload a .dxf drawing, or choose the size by area.")
DRAW_IT = ("Click the corners of your building on the grid, or upload a .dxf drawing of its outside: one closed line with right angles, "
           "on a layer called OUTLINE if there is more in the drawing.")


def build_demo(planner: Planner, local: bool = True, note: str = "") -> gr.Blocks:
    """`local`: only people on this computer can open the page, so its buttons may start programs here (never with --share).
    `note`: a line at the bottom, for people who don't know where the plans come from."""
    cad, blender = cad_program() if local else None, blender_program()
    low, high = planner.area_range
    fills, keeps = planner.filler is not None, getattr(planner, "keeper", None) is not None
    language_model = words.reader()  # None: short descriptions still work, they are read by rule
    with gr.Blocks(title="Floor plan generator", fill_width=True) as demo:
        with gr.Row(elem_id="head"):
            gr.HTML(page.HEADING)
            to_saved = gr.Button(visible=False, scale=0, elem_id="to_saved")
        with gr.Row(elem_id="words"):
            told = gr.Textbox(show_label=False, container=False, max_length=600, scale=1, elem_id="told",
                              placeholder="Describe the home: a flat of about 90 m² for a couple with two children, two bathrooms and a storage room")
            fill = gr.Button("Draw this home", scale=0)
        heard = gr.Markdown(elem_id="heard", visible=False)
        clear = gr.State(False)  # was the description understood?
        made, at, building, furnished = gr.State([]), gr.State(0), gr.State(None), gr.State(True)
        before = gr.State(None)  # the new plans, while the saved ones are shown: (plans, which one)
        with gr.Row():
            with gr.Column(elem_id="form"):
                gr.HTML("<h2>How big?</h2>")
                size = gr.Radio([BY_AREA, BY_BUILDING], value=BY_AREA, show_label=False, container=False, elem_classes="switch", visible=fills)
                area = gr.Slider(low, high, value=80, step=1, label="Inside area in m²", elem_id="area")
                with gr.Column(visible=False) as drawing:
                    upload = gr.File(show_label=False, file_types=[".dxf"], height=134, elem_id="upload")
                    read = gr.Markdown(DRAW_IT, elem_classes="hint")
                    change = gr.Button("Change the building", visible=False, elem_id="change")
                gr.HTML("<h2 class='ask'>Which rooms?</h2>")
                mode = gr.Radio([BY_ROOM, BY_NUMBER], value=BY_ROOM, show_label=False, container=False, elem_classes="switch")
                with gr.Column() as pick:
                    wish = page.steppers(ROOMS)
                    gr.HTML("<p class='hint'>Every home also gets a living room, a kitchen and a hall.</p>")
                with gr.Column(visible=False) as count:
                    rooms = page.steppers({"rooms": ("Rooms in total", 1, MAX_ROOMS, 8)})
                    gr.HTML("<p class='hint'>Halls, bathrooms and closets count as rooms.</p>")
                button = gr.Button("Draw plans", variant="primary", elem_id="draw")
                with gr.Accordion("Repeat an earlier result", open=False, elem_id="repeat"):
                    seed = gr.Textbox(label="Seed", info="The number in the corner of the drawing. Leave empty for new plans.", max_length=9)
            with gr.Column(elem_id="result"):
                choice = gr.HTML(visible=False, js_on_load=page.STRIP_JS, elem_id="plans")
                sheet = gr.HTML(page.empty_sheet(80), js_on_load=page.SHEET_JS, elem_id="sheet")
                with gr.Row(visible=False, elem_id="take") as programs:
                    to_keep = gr.Button("Save plan", visible=local)
                    to_cad = gr.Button(f"Open in {name_of(cad)}" if cad else "Open in AutoCAD", visible=cad is not None)
                    to_blender = gr.Button("Open in Blender" if local else "Make a Blender file", visible=blender is not None)
                    with gr.Row(elem_id="downloads"):
                        gr.HTML("Download", elem_classes="label")
                        get = [gr.DownloadButton(what) for what in ("Picture", "Sheet to print", "CAD drawing", "3D model")]
                        get_blend = gr.DownloadButton("Blender file", visible=False)
                said = gr.Markdown(elem_id="said")
                facts = gr.HTML(visible=False)
                model3d = gr.Model3D(label="3D model: drag to turn, scroll to zoom", clear_color=(1.0, 1.0, 1.0, 1.0), height=480, camera_position=(90, 28, None),
                                     elem_id="model", visible=False)
        shown = [sheet, model3d, facts, programs, *get, get_blend, change, to_keep, said, at]
        is_saved = lambda p: saved.is_saved(p, SAVED_DIR)
        keep_button = lambda p: gr.update(value="Remove from saved" if is_saved(p) else "Save plan")

        def saved_button(showing: bool = False):
            n = len(saved.load(SAVED_DIR)) if local else 0
            return gr.update(value="Back to new plans" if showing else f"Saved plans ({n})", visible=showing or n > 0)

        def show(plans: list[dict], k: int, full: bool, new: bool = False, keep=()):
            p, files = plans[k], plans[k]["files"][full]
            # rooms can only be kept in a building that was given: for plans by area it missed its target (docs/v2_keep_rooms.md)
            return (page.plan_sheet(p, k, len(plans), new, full, keeps and p["fills"], keep), gr.update(visible=True), gr.update(value=page.checks(p), visible=True), gr.update(visible=True),
                    files["image"], files["pdf"], files["dxf"], files["glb"], gr.update(value=files["blend"], visible=Path(files["blend"]).exists()), gr.update(visible=p["fills"] and "saved" not in p), keep_button(p), "", k)

        def nothing(how, area_m2, corners, title="", text=""):
            """The sheet before there is a plan, or with the reason why there is none."""
            return (page.board(corners, title, text) if how == BY_BUILDING else page.empty_sheet(area_m2, title, text), gr.update(visible=False), gr.update(visible=False),
                    gr.update(visible=False), None, None, None, None, gr.update(visible=False), gr.update(visible=False), gr.skip(), "", 0)

        def fill_in(text, how_big):
            """The form from a description. A building that is being drawn keeps its size."""
            if not (text or "").strip():
                return gr.skip(), gr.skip(), gr.skip(), gr.update(value="Type a description first, for example: two bedrooms, 75 m².", visible=True, elem_classes=[]), False
            try:
                found = words.understood(words.read(text.strip()[:600], language_model), text, planner.usual_area, planner.area_range, how_big == BY_BUILDING)
            except words.WordsError as e:
                return gr.skip(), gr.skip(), gr.skip(), gr.update(value=str(e), visible=True, elem_classes="doubt"), False
            check = found["check"]
            then = f"\n\n**Please check the form, then click Draw plans:** {'; '.join(check[:4])}." if check else " To change something, correct the form and click Draw plans."
            return (found["area"] if how_big == BY_AREA else gr.skip(), BY_ROOM, found["wish"],
                    gr.update(value=f"I understood: {words.in_words(found)}{then}", visible=True, elem_classes="doubt" if check or found["ignored"] else []), not check)

        def go_on(understood):
            if not understood:  # the reason is on the page already; this only ends the chain before anything is drawn
                raise gr.Error("not understood", visible=False, print_exception=False)

        def start_again(how, area_m2, corners):
            return gr.update(visible=how == BY_AREA), gr.update(visible=how == BY_BUILDING), [], gr.update(visible=False), *nothing(how, area_m2, corners)

        def drawn(event: gr.EventData):
            """A building drawn or changed on the sheet. The sheet shows it already, so it is only replaced to say what is wrong."""
            corners = event.outline
            if not corners:
                return None, DRAW_IT, None, gr.skip()
            try:
                outer = drawn_outline(corners)
            except OutlineError as e:
                return None, DRAW_IT, None, page.board(corners, "This building can't be used", str(e))
            return ring(outer).tolist(), outline_text(outer, []), None, gr.skip()

        def take(file, area_m2):
            corners, text = None, DRAW_IT
            if file:
                try:
                    outer, notes = read_outline(Path(file))
                    corners, text = ring(outer).tolist(), outline_text(outer, notes)
                except OutlineError as e:
                    text = f"**This drawing can't be used.** {e}"
            return corners, text, [], gr.update(visible=False), *nothing(BY_BUILDING, area_m2, corners)

        def run(how_big, area_m2, corners, how, wanted, number, seed_value, full, progress=gr.Progress()):
            if how_big == BY_BUILDING and not corners:
                return [], gr.update(visible=False), *nothing(how_big, area_m2, None, *ADD_IT)
            corners = corners if how_big == BY_BUILDING else None
            r = make(planner, area_m2, {k: int(v) for k, v in wanted.items()} if how == BY_ROOM else int(number["rooms"]), seed_value,
                     lambda t, found: progress((t - 1) / LONGER, desc=f"{found} of {WANT} plans found, drawing {AHEAD} more"),
                     Polygon(corners) if corners else None)
            if not r["plans"]:
                return [], gr.update(visible=False), *nothing(how_big, area_m2, corners, r["title"], r["text"])
            return r["plans"], gr.update(value=page.strip(r["plans"]), visible=True), *show(r["plans"], 0, full, new=True)

        def model_of(plans, k, full):
            """On its own, after the rest: the viewer stays blank when it appears together with its first model."""
            return plans[k]["files"][full]["glb"] if plans else None

        def pick_plan(plans, full, event: gr.SelectData):
            return show(plans, event.index, full)

        def turn_furniture(plans, k, event: gr.SelectData):
            full = bool(event.value["furniture"])
            return full, *show(plans, k, full, keep=event.value.get("keep", ()))

        def draw_rest(plans, k, full, event: gr.EventData, progress=gr.Progress()):
            """New plans around the rooms that were marked on the sheet. The plan they come from stays the first one, to compare."""
            keep = sorted(int(i) for i in event.keep)
            found = redraw(planner, plans[k], keep, lambda t, n: progress((t - 1) / LONGER, desc=f"{n} of {WANT - 1} plans found, drawing {AHEAD} more"))
            if len(found) == 1:
                text = f"No other plan fits around {'this room' if len(keep) == 1 else 'these rooms'} in {LONGER} tries. Try again, or keep {'another one' if len(keep) == 1 else 'fewer'}."
                return gr.skip(), gr.skip(), *[{said: text}.get(c, gr.skip()) for c in shown]
            return found, gr.update(value=page.strip(found, 1), visible=True), *show(found, 1, full, new=True)

        def turn_saved(plans, k, new, how, area_m2, corners, full):
            """Save the plan on the sheet, or take it out again. While the saved plans are shown, the next one takes its place."""
            (saved.remove if is_saved(plans[k]) else saved.save)(plans[k], SAVED_DIR)
            if "saved" not in plans[k]:
                text = "Saved. You find it under Saved plans, at the top." if is_saved(plans[k]) else "Removed from the saved plans."
                some = {to_keep: keep_button(plans[k]), said: text}
                return gr.skip(), saved_button(), gr.skip(), gr.skip(), *[some.get(c, gr.skip()) for c in shown]
            left = saved.load(SAVED_DIR)
            if not left:
                return look_at_saved(plans, k, new, how, area_m2, corners, full)
            k = min(k, len(left) - 1)
            return gr.skip(), saved_button(True), left, gr.update(value=page.strip(left, k), visible=True), *show(left, k, full)

        def look_at_saved(plans, k, new, how, area_m2, corners, full):
            """The saved plans in the place of the new ones, or back."""
            if new is None:
                kept = saved.load(SAVED_DIR)
                if not kept:
                    return None, saved_button(), plans, gr.skip(), *[gr.skip() for _ in shown]
                return (plans, k), saved_button(True), kept, gr.update(value=page.strip(kept), visible=True), *show(kept, 0, full, new=True)
            plans, k = new
            if not plans:
                return None, saved_button(), [], gr.update(visible=False), *nothing(how, area_m2, corners)
            return None, saved_button(), plans, gr.update(value=page.strip(plans, k), visible=True), *show(plans, k, full, new=True)

        def open_cad(plans, k, full):
            try:
                open_with(cad, Path(plans[k]["files"][full]["dxf"]))
            except (OSError, subprocess.SubprocessError) as e:
                return f"{name_of(cad)} could not open the drawing ({e}). You can download the CAD drawing and open it yourself."
            return f"Opened plan {k + 1} in {name_of(cad)}."

        def open_blender(plans, k, full):
            try:
                file = add_blend(plans[k], full)
                if local:
                    open_with(blender, Path(file))
            except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                return gr.update(), f"That did not work: {e}"
            return gr.update(value=file, visible=True), f"Opened plan {k + 1} in Blender." if local else "The Blender file is ready to download."

        area.change(lambda a, plans: gr.skip() if plans else page.empty_sheet(a), [area, made], sheet, show_progress="hidden", trigger_mode="always_last")
        size.change(start_again, [size, area, building], [area, drawing, made, choice, *shown], show_progress="hidden")
        upload.upload(take, [upload, area], [building, read, made, choice, *shown], show_progress="hidden")
        upload.clear(take, [upload, area], [building, read, made, choice, *shown], show_progress="hidden")
        sheet.edit(drawn, None, [building, read, upload, sheet], show_progress="hidden", trigger_mode="always_last")
        change.click(start_again, [size, area, building], [area, drawing, made, choice, *shown], show_progress="hidden")
        mode.change(lambda how: (gr.update(visible=how == BY_ROOM), gr.update(visible=how == BY_NUMBER)), mode, [pick, count], show_progress="hidden")
        to_sheet = "() => { if (innerWidth <= 900) document.getElementById('sheet').scrollIntoView({block: 'start'}); }"
        button.click(None, js=to_sheet)
        reading = lambda text: gr.update(value="Reading your description …", visible=True) if (text or "").strip() else gr.skip()
        told_well = [event(reading, told, heard, show_progress="hidden").then(fill_in, [told, size], [area, mode, wish, heard, clear], show_progress_on=fill).then(
            go_on, clear, None, show_progress="hidden") for event in (told.submit, fill.click)]
        for draw in (button.click, *(e.success for e in told_well)):
            draw(run, [size, area, building, mode, wish, rooms, seed, furnished], [made, choice, *shown], show_progress_on=sheet).then(
                model_of, [made, at, furnished], model3d, show_progress="hidden")
        choice.select(pick_plan, [made, furnished], shown, show_progress="hidden").then(model_of, [made, at, furnished], model3d, show_progress="hidden")
        sheet.select(turn_furniture, [made, at], [furnished, *shown], show_progress="hidden").then(model_of, [made, at, furnished], model3d, show_progress="hidden")
        look = [sheet.edit, upload.upload, upload.clear, change.click, size.change, button.click, sheet.retry, *(e.success for e in told_well)]  # all of these show something new
        for e in told_well:
            e.success(None, js=to_sheet)
        for event in look:
            event(lambda: (None, saved_button()), None, [before, to_saved], show_progress="hidden")
        demo.load(saved_button, None, to_saved, show_progress="hidden")
        to_keep.click(turn_saved, [made, at, before, size, area, building, furnished], [before, to_saved, made, choice, *shown], show_progress="hidden").then(
            model_of, [made, at, furnished], model3d, show_progress="hidden")
        to_saved.click(look_at_saved, [made, at, before, size, area, building, furnished], [before, to_saved, made, choice, *shown], show_progress="hidden").then(
            model_of, [made, at, furnished], model3d, show_progress="hidden")
        if note:
            gr.HTML(f'<p class="note">{note}</p>')
        sheet.retry(draw_rest, [made, at, furnished], [made, choice, *shown], show_progress_on=sheet).then(model_of, [made, at, furnished], model3d, show_progress="hidden")
        to_cad.click(open_cad, [made, at, furnished], said, show_progress_on=said)
        to_blender.click(open_blender, [made, at, furnished], [get_blend, said], show_progress_on=said)
    return demo


def own_or_fetched() -> dict[str, Path]:
    """Weights and room lists: those trained on this computer, or else the published ones."""
    own = {"ckpt": (DEFAULT_CKPT, "rooms.pt"), "outline_ckpt": (OUTLINE_CKPT, "outline.pt"), "keep_ckpt": (KEEP_CKPT, "keep.pt"), "floors": (FLOORS, "room_lists.jsonl")}
    missing = [name for p, name in own.values() if not p.exists()]
    there = weights.fetch(WEIGHTS_DIR, missing) if missing else {}
    return {k: p if p.exists() else there[name] for k, (p, name) in own.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, help="other weights than the usual ones")
    p.add_argument("--outline_ckpt", type=Path, help="weights that fill a building outline")
    p.add_argument("--keep_ckpt", type=Path, help="weights that draw rooms around rooms that stay")
    p.add_argument("--device", choices=("mps", "cuda", "cpu"))
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--share", action="store_true", help="also create a temporary public Gradio link")
    args = p.parse_args(argv)
    try:
        use = own_or_fetched()
    except weights.FetchError as e:
        print(e)
        return 1
    use |= {k: v for k in ("ckpt", "outline_ckpt", "keep_ckpt") if (v := getattr(args, k))}
    if not use["ckpt"].exists():
        print(f"no weights at {use['ckpt']}")
        return 1
    planner = Planner(use["ckpt"], args.device, use["outline_ckpt"], use["keep_ckpt"], use["floors"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"ready on {planner.device}")
    build_demo(planner, local=not args.share).launch(server_name="127.0.0.1", server_port=args.port, share=args.share, allowed_paths=[str(OUTPUT_DIR), str(SAVED_DIR)],
                                                         max_file_size="10mb",
                                                         theme=page.theme(), css=page.CSS, head=page.HEAD, footer_links=[])
    return 0


if __name__ == "__main__":
    sys.exit(main())
