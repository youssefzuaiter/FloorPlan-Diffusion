"""Drawing, 3D model and page logic of the v2 app, without the neural network."""

import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

import app_v2
from src.v2.build import build_plan
from src.v2.data import GROUPS
from src.v2.draw import draw_plan, room_names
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
    assert len(good) == 2 and "passed on try 2" in good[0]["checks"] and "passed on try 3" in good[1]["checks"]
    assert "4 of 4" in good[0]["checks"] and "unusual" not in good[0]["checks"] and "from a hall" not in good[0]["checks"]
    assert len({f for p in good for f in p["files"]}) == 6  # every plan has its own picture, 3D model and CAD drawing
    assert "unusual" in app_v2.make(Fake(), 100, 4, 7)["plans"][0]["checks"]
    assert "Choose at least 2 rooms" in app_v2.make(Fake(), 54, {"bedroom": 0}, 7)["text"]
    Fake.found = 0
    bad = app_v2.make(Fake(), 54, 4, None)
    assert bad["plans"] == [] and "No plan passed" in bad["text"]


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

    assert "change the rooms" in app_v2.make(Fake(), 80, 4, 1, outer=outer)["text"]
    assert asked == [(60, 71.0)]  # not the 80 m² of the slider
    picture, text = app_v2.outline_card(outer, ["A note."])
    assert "10.00 × 8.00 m" in text and "60 m²" in text and "A note." in text
    w, h = picture.size
    assert picture.getpixel((w // 2, h // 2)) != (255, 255, 255) and picture.getpixel((w - 5, h - 5)) == (255, 255, 255)


def test_an_empty_or_zero_seed_means_new_plans_each_time():
    seen = []

    class Fake:
        device = "cpu"

        def usual_area(self, rooms):
            return None

        def plans(self, area, rooms, seed, on_try, outer=None):
            seen.append(seed)
            return []

    for given in (None, "", 0, 0, 159730):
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
