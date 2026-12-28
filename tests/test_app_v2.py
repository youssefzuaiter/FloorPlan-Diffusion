"""Drawing, 3D model and page logic of the v2 app, without the neural network."""

from pathlib import Path

import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

import app_v2
from src.v2 import page
from src.v2.build import build_plan
from src.v2.data import GROUPS
from src.v2.draw import draw_plan, frame, room_names
from src.v2.mesh import CEILING_HEIGHT_M, build_scene, rectangles

G = [GROUPS.index(n) for n in ("living", "bedroom", "bath", "entry")]
SHAPES = [[[0, 0], [5, 0], [5, 4], [0, 4]], [[5, 0], [9, 0], [9, 4], [5, 4]], [[0, 4], [3, 4], [3, 6], [0, 6]], [[3, 4], [9, 4], [9, 6], [3, 6]]]


@pytest.fixture
def plan():
    p = build_plan(SHAPES, G, 54.0)
    assert p["complete"], (p["why"], p["awkward"], p["dark"])
    return p


def test_rectangles_cover_a_shape_with_a_hole_exactly():
    shape = box(0, 0, 5, 4).difference(box(1, 1, 2, 3)).union(box(5, 1, 7, 2))
    r = [box(*q) for q in rectangles(shape)]
    assert sum(q.area for q in r) == pytest.approx(shape.area)
    assert unary_union(r).symmetric_difference(shape).area < 1e-9


def test_3d_model_has_the_right_size_and_open_doorways(plan):
    scene = build_scene(plan, G)
    x0, y0, x1, y1 = plan["outer"].bounds
    low, high = scene.bounds
    assert high[1] == pytest.approx(CEILING_HEIGHT_M)
    assert high[0] - low[0] == pytest.approx(x1 - x0, abs=1e-3)
    assert high[2] - low[2] == pytest.approx(y1 - y0, abs=1e-3)
    walls = scene.geometry["walls"]
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    v = walls.triangles.reshape(-1, 3, 3)
    for o, solid_low in [(d, False) for d in plan["doors"] + plan["entrances"]] + [(w, True) for w in plan["windows"]]:
        c = np.array(o["box"].centroid.coords[0]) - centre
        over = (v[:, :, 0].min(1) < c[0]) & (v[:, :, 0].max(1) > c[0]) & (v[:, :, 2].min(1) < c[1]) & (v[:, :, 2].max(1) > c[1])
        lowest = v[over][:, :, 1].min()
        assert lowest == pytest.approx(0.0 if solid_low else 2.1)  # window: sill from the floor; door: only the part above 2.1 m


def test_glb_opens_again_and_the_drawing_is_not_blank(plan, tmp_path):
    from src.v2.mesh import save_glb
    back = trimesh.load(save_glb(plan, G, tmp_path / "p.glb"))
    assert len(back.geometry) == 4 + len(G)
    image = np.asarray(draw_plan(plan, G))
    assert image.shape[2] == 3 and len(np.unique(image.reshape(-1, 3), axis=0)) > 50


def test_names_are_numbered_only_when_needed():
    assert room_names([GROUPS.index(n) for n in ("bedroom", "kitchen", "bedroom", "entry")]) == ["Bedroom 1", "Kitchen", "Bedroom 2", "Hall"]


def test_page_shows_the_plans_or_says_clearly_that_none_was_found(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(app_v2, "OUTPUT_DIR", tmp_path)

    class Fake:
        device, found = "cpu", 2

        def usual_area(self, rooms):
            return 30, 60

        def plans(self, area, rooms, seed, on_try, outer=None):
            if rooms == {"bedroom": 0}:
                raise ValueError("choose at least 2 rooms")
            return [{"area": area, "rooms": 4, "tries": k + 2, "plan": plan, "groups": G} for k in range(self.found)]

    good = app_v2.make(Fake(), 54, 4, 7)["plans"]
    assert len(good) == 2 and "passed on try 2" in good[0]["title"] and "passed on try 3" in good[1]["title"]
    assert ("Number of rooms", "4 of 4") in good[0]["checks"] and not any("from a hall" in what for what, _ in good[0]["checks"])
    files = {p["files"][full][kind] for p in good for full in (True, False) for kind in ("image", "glb", "dxf")}
    assert len(files) == 12 and all(Path(f).stat().st_size for f in files)  # every plan has its own picture, 3D model and CAD drawing
    assert good[0]["note"] == "" and "unusual" in app_v2.make(Fake(), 100, 4, 7)["plans"][0]["note"]
    sheet, below, choices = page.plan_sheet(good[1], 1, 2), page.checks(good[1]), page.strip(good, 1)
    assert "2 of 2" in sheet and "54.0 m²" in sheet and "4 of 4" in below and choices.count("<button") == 2
    assert all(sheet.count(f'data-room="{i}"') == 2 for i in range(4))  # each room is in the list and on the plan, so that one can light up the other
    assert "Choose at least 2 rooms" in app_v2.make(Fake(), 54, {"bedroom": 0}, 7)["text"]
    Fake.found = 0
    bad = app_v2.make(Fake(), 54, 4, None)
    assert bad["plans"] == [] and "No plan passed" in bad["title"] and "Press the button again" in bad["text"]


def test_the_files_show_the_doors_the_way_the_furniture_needs_them(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(app_v2, "OUTPUT_DIR", tmp_path)
    turned = tuple((k + 1) % 4 for k in app_v2.furnish(plan, G)["hung"])
    monkeypatch.setattr(app_v2, "furnish", lambda plan, groups: {"items": [], "missing": {}, "hung": turned, "doors_hit": 0, "small_living": False, "dark_kitchen": False, "shower_behind": False, "names": ["A", "B", "C", "D"]})
    drawn = []
    monkeypatch.setattr(app_v2, "draw_plan", lambda p, g, f=None: drawn.append(p["hung"]) or draw_plan(p, g, f))
    app_v2.with_files([{"plan": plan, "groups": G, "tries": 1, "area": 54.0, "rooms": 4}], 1, None)
    assert drawn == [turned, turned] and "hung" not in plan


def test_a_large_hall_gets_no_tick(plan):
    plan |= {"halls": 0.25, "wide_hall": True}
    result = {"area": 54, "rooms": 4, "tries": 32, "plan": plan, "groups": G}
    fine = page.checks({"title": "", "note": "", "checks": [("Halls, share of the home", "14 %")]})
    large = page.checks({"title": "", "note": "", "checks": [("Halls, share of the home", "25 %, more than usual")]})
    assert app_v2.describe(result, 7)["title"].startswith("Large hall") and "M3 9.5" in fine and "M3 9.5" not in large


def test_what_is_wrong_with_a_plan_is_said_first(plan):
    result = {"area": 54, "rooms": 4, "tries": 3, "plan": plan, "groups": G, "furniture": {"items": [], "missing": {}, "doors_hit": 0, "small_living": False, "dark_kitchen": False, "shower_behind": False}}
    fine = app_v2.describe(result, 7)
    assert fine["title"] == "All checks passed on try 3" and ("Doors that hit each other", "none") in fine["checks"]
    result["furniture"] |= {"missing": {2: ["a shower"]}, "doors_hit": 1, "small_living": True}
    poor = app_v2.describe(result, 7)
    assert poor["title"] == "Valid, but not everything is right"
    said = dict(poor["checks"][:3])
    assert said == {"Rooms without space for what they need": "1: look at the red notes", "Doors that hit each other": "1: look at the doors",
                    "Living room larger than every bedroom": "no: look at the sizes"}
    assert page.checks(poor | {"note": ""}).count("M3 9.5") == len(poor["checks"]) - 3
    result["furniture"]["dark_kitchen"] = True
    assert app_v2.describe(result, 7)["checks"][0] == ("Kitchen with a window, or open to a room with one", "no: look at the kitchen")


def test_a_plan_that_breaks_a_rule_never_looks_like_a_valid_one(plan):
    names = app_v2.room_names(G, plan)
    told = app_v2.describe({"area": 54, "rooms": 5, "tries": 3, "plan": plan, "groups": G, "broken": {"path": [1], "tight": [2], "size": [2]}}, 7)
    assert told["title"] == "Not a valid plan: it breaks 3 rules" and told["compare"][0] == "Not valid"
    said = dict(told["checks"])
    assert said["No main room behind a bathroom, closet or storage room"] == f"no: look at {names[1].lower()}"
    assert said["Clear 70 cm path to every main room, bedroom and bathroom"] == said["Every room of a usual size"] == f"no: look at {names[2].lower()}"
    assert page.checks(told | {"note": ""}).count("M3 9.5") == len(told["checks"]) - 3


def test_the_rooms_light_up_where_they_are_on_the_picture(plan):
    """The picture and the shapes laid over it use the same frame."""
    picture, (left, top, w, h) = draw_plan(plan, G), frame(plan)
    assert abs(picture.width / picture.height - w / h) < 0.01
    for room in plan["rooms"]:
        x0, y0, x1, y1 = room.bounds
        assert left < x0 and top < y0 and x1 < left + w and y1 < top + h
        x, y = x0 + 0.3, y0 + 0.3  # near a corner: no name there
        assert picture.getpixel((int((x - left) / w * picture.width), int((y - top) / h * picture.height))) != picture.getpixel((2, 2)) or room is plan["rooms"][3]


def test_an_uploaded_outline_sets_the_area_and_its_picture_shows_the_shape():
    outer = Polygon([(-5, -4), (5, -4), (5, 1), (2, 1), (2, 4), (-5, 4)])
    asked = []

    class Fake:
        device = "cpu"

        def usual_area(self, rooms):
            return None

        def plans(self, area, rooms, seed, on_try, outer=None):
            asked.append((round(area), outer.area))
            return []

    assert "or change the rooms" in app_v2.make(Fake(), 80, 4, 1, outer=outer)["text"]
    assert asked == [(60, 71.0)]  # not the 80 m² of the slider
    text, sheet = app_v2.outline_text(outer, ["A note."]), page.board([[-5, -4], [5, -4], [5, 4], [-5, 4]], "Add <it>", "Why.")
    assert "10.00 × 8.00 m" in text and "60 m²" in text and "A note." in text
    assert 'data-corners="[[-5, -4], [5, -4], [5, 4], [-5, 4]]"' in sheet and "Your building" in sheet and "Add &lt;it&gt;" in sheet
    assert "10.0 × 8.0 m" in page.empty_sheet(80) and "Your building" not in page.empty_sheet(80)


def test_an_empty_or_zero_seed_means_new_plans_each_time():
    seen = []

    class Fake:
        device = "cpu"

        def usual_area(self, rooms):
            return None

        def plans(self, area, rooms, seed, on_try, outer=None):
            seen.append(seed)
            return []

    for given in (None, "", "0", " x", " 159730 "):
        app_v2.make(Fake(), 80, 4, given)
    assert seen[-1] == 159730 and 0 not in seen and len(set(seen)) == 5


def test_only_an_uploaded_outline_uses_the_weights_trained_on_outlines(monkeypatch, tmp_path):
    """Requests without an outline keep the weights they were measured with."""
    used, area, fills = [], tmp_path / "area.pt", tmp_path / "outline.pt"
    area.touch()
    floors = [{"plan": "p", "floor": "1", "area_m2": 60.0 + i, "rooms": [{"group": g, "type": "", "area_m2": 10.0, "corners": [[0, 0]] * 4} for g in range(6)]} for i in range(3)]
    monkeypatch.setattr(app_v2, "load_floors", lambda *a: floors)
    monkeypatch.setattr(app_v2, "load_model", lambda ckpt, device: ckpt.name)
    monkeypatch.setattr(app_v2, "several", lambda model, *a, **k: used.append((model, k["outer"] is not None)) or [])
    outer = Polygon([(-5, -4), (5, -4), (5, 4), (-5, 4)])

    without = app_v2.Planner(area, "cpu", fills)  # no such file: the upload is not offered
    assert without.filler is None
    fills.touch()
    planner = app_v2.Planner(area, "cpu", fills)
    planner.plans(80, 6, 1)
    planner.plans(80, 6, 1, outer=outer)
    assert used == [("area.pt", False), ("outline.pt", True)]


def test_the_program_buttons_open_the_plan_on_the_sheet(monkeypatch):
    """Without starting AutoCAD or Blender."""
    class Fake:
        area_range, filler = (25, 190), None

    opened = []
    monkeypatch.setattr(app_v2, "cad_program", lambda: "/Applications/Some CAD.app")
    monkeypatch.setattr(app_v2, "blender_program", lambda: "/Applications/Blender.app")
    monkeypatch.setattr(app_v2, "open_with", lambda program, file: opened.append((program, str(file))))
    monkeypatch.setattr(app_v2, "add_blend", lambda p, full: p["files"][full]["blend"])
    calls = {f.fn.__name__: f.fn for f in app_v2.build_demo(Fake()).fns.values() if f.fn}
    plans = [{"files": {full: {kind: f"{k}{'' if full else '_empty'}.{kind}" for kind in ("dxf", "blend")} for full in (True, False)}} for k in range(3)]
    assert calls["open_cad"](plans, 2, True) == "Opened plan 3 in Some CAD."
    assert calls["open_blender"](plans, 1, False)[1] == "Opened plan 2 in Blender."
    assert opened == [("/Applications/Some CAD.app", "2.dxf"), ("/Applications/Blender.app", "1_empty.blend")]
    monkeypatch.setattr(app_v2, "open_with", lambda *a: (_ for _ in ()).throw(OSError("not found")))
    assert "could not open" in calls["open_cad"](plans, 0, True) and "did not work" in calls["open_blender"](plans, 0, True)[1]


def test_enter_in_the_description_draws_the_plans(monkeypatch):
    """Pressing Enter, or the button next to it, reads the description and then draws; what can't be read draws nothing."""
    class Fake:
        area_range, filler = (25, 190), None
        usual_area = staticmethod(lambda wish: (40, 60))

    monkeypatch.setattr(app_v2.words, "reader", lambda: "a model")
    demo = app_v2.build_demo(Fake())
    fns = demo.fns
    after = lambda i: [k for k, f in fns.items() if f.trigger_after == i]
    named = lambda k: fns[k].fn.__name__ if fns[k].fn else ""
    starts = [k for k, f in fns.items() if any(e in ("submit", "click") for _, e in f.targets) and "fill_in" in map(named, after(k))]
    assert len(starts) == 2  # Enter and the button
    for k in starts:
        read = next(i for i in after(k) if named(i) == "fill_in")
        check = next(i for i in after(read) if named(i) == "go_on")
        assert [fns[i].trigger_only_on_success for i in after(check) if named(i) == "run"] == [True]
    calls = {f.fn.__name__: f.fn for f in fns.values() if f.fn}
    assert calls["fill_in"]("  ", app_v2.BY_AREA)[-1] is False
    monkeypatch.setattr(app_v2.words, "ask", lambda text, model: {"bedrooms": 2})
    area, *_, heard, _ = calls["fill_in"]("two bedrooms", app_v2.BY_AREA)
    assert area == 50 and "so I took 50 m²" in heard["value"]
    *_, heard, understood = calls["fill_in"]("two bedrooms", app_v2.BY_BUILDING)
    assert understood and "comes from your building" in heard["value"] and "m²" not in heard["value"]
    *_, heard, understood = calls["fill_in"]("two bedrooms for four people, 80 m2", app_v2.BY_AREA)  # doubtful: the form is filled in, but nothing is drawn yet
    assert not understood and "Please check the form" in heard["value"] and heard["elem_classes"] == "doubt"
    calls["go_on"](True)
    with pytest.raises(app_v2.gr.Error):
        calls["go_on"](False)
