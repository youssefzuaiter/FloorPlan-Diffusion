"""Garage doors, kitchens without a window, and small changes to a finished plan (src/v2/build.py, src/v2/adjust.py)."""

import ezdxf
import numpy as np
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from src.v2.adjust import improve, other_doors, wider
from src.v2.build import GATE, GATE_CLEAR, build_plan
from src.v2.data import GROUPS
from src.v2.export import plan_shapes, save_dxf
from src.v2.furnish import dark_kitchen, faults, furnish
from src.v2.mesh import build_scene
from src.v2.routes import odd_sizes
from src.v2.sheet import save_pdf

g = lambda *names: [GROUPS.index(n) for n in names]
rect = lambda x, y, w, h: [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
KINDS = g("living", "bedroom", "bath", "entry", "kitchen", "garage")


def home(deep=5.6, wide=3.6):
    """A garage on the right, with its short side to the street above (y = 0)."""
    shapes = [rect(0, 0, 5, 4), rect(0, 5.5, 4, 3), rect(4, 5.5, 2.5, 3), rect(0, 4, 8, 1.5), rect(5, 0, 3, 4), rect(8, 0, wide, deep)]
    return build_plan(shapes, KINDS, None, rename=False)


def finished(plan, area=None):
    return {"plan": plan, "groups": plan["groups"], "types": [""] * len(plan["groups"]), "area": area or plan["area_m2"], "fixed": area is None, "furniture": furnish(plan, plan["groups"])}


def test_a_garage_gets_a_door_that_a_car_can_drive_through():
    plan = home()
    (gate,), room = plan["gates"], plan["rooms"][5]
    x0, y0, x1, y1 = gate["box"].bounds
    assert gate["room"] == 5 and max(x1 - x0, y1 - y0) == pytest.approx(GATE) and gate["box"].distance(room) < 0.01
    outside = gate["box"].buffer(GATE_CLEAR - 0.1, cap_style="square").difference(plan["outer"])
    assert any(p.area > 0.9 * GATE * GATE_CLEAR for p in getattr(outside, "geoms", [outside]))
    assert gate["box"].intersection(plan["walls"]).area < 1e-6  # it is an opening, not painted on a wall
    assert all(gate["box"].distance(o["box"]) > 0.1 for o in plan["entrances"] + plan["windows"] + plan["doors"])
    found = furnish(plan, plan["groups"])
    car = next(i for i in found["items"] if i.kind == "car")
    b = box(*car.box)
    straight = x1 - x0 > y1 - y0
    assert abs(car.ny if straight else car.nx) == 1 and b.distance(gate["box"]) > 0.3                 # in line with the door
    middle = b.centroid.x - (x0 + x1) / 2 if straight else b.centroid.y - (y0 + y1) / 2
    assert abs(middle) + 0.9 <= GATE / 2 and 5 not in found["missing"]


def test_a_garage_that_is_too_short_says_so_and_one_no_car_fits_into_is_not_valid():
    short = home(deep=4.6)
    assert short["complete"] and furnish(short, short["groups"])["missing"][5] == ["a car"]
    assert odd_sizes(["garage"], [1.3], [0.8]) == odd_sizes(["garage"], [16.0], [2.2]) == [0] and odd_sizes(["garage"], [16.0], [3.0]) == []
    assert not home(deep=3.0)["complete"]


def test_every_file_shows_the_garage_door(tmp_path):
    plan = home()
    shapes = plan_shapes(plan, plan["groups"])
    assert len(shapes["gates"]) == 1 and len(shapes["doors"]) == len(plan["doors"]) + len(plan["entrances"])
    doc = ezdxf.readfile(save_dxf(plan, plan["groups"], tmp_path / "plan.dxf"))
    (block,) = doc.modelspace().query('INSERT[layer=="GARAGE DOORS"]')
    assert block.dxf.name == "GARAGE DOOR" and max(block.dxf.xscale, block.dxf.yscale) == pytest.approx(1000 * GATE, abs=1) and not doc.audit().errors
    scene = build_scene(plan, plan["groups"])
    assert "garage_doors" in scene.geometry and scene.geometry["garage_doors"].bounds[0][1] == pytest.approx(0)
    assert save_pdf(plan, plan["groups"], tmp_path / "plan.pdf").stat().st_size > 1000


def test_plans_saved_before_there_were_garage_doors_still_open(tmp_path):
    old = {k: v for k, v in home().items() if k != "gates"}
    assert plan_shapes(old, old["groups"])["gates"] == [] and "garage_doors" not in build_scene(old, old["groups"]).geometry


def test_a_kitchen_without_a_window_is_open_to_a_bright_room():
    # the kitchen (4) lies in the middle: living room above, hall below, bedroom and bathroom beside it
    shapes = [rect(0, 0, 10, 4), rect(0, 4, 3.5, 5), rect(6.5, 4, 3.5, 5), rect(3.5, 7, 3, 2), rect(3.5, 4, 3, 3)]
    plan = build_plan(shapes, g("living", "bedroom", "bath", "entry", "kitchen"), None, rename=False)
    assert 4 not in {w["room"] for w in plan["windows"]}
    (wide,) = [d for d in plan["doors"] if d.get("open")]
    assert wide["rooms"] == (0, 4) and max(np.ptp(np.array(wide["box"].bounds).reshape(2, 2), axis=0)) >= 1.5 and sum(d["rooms"] == (0, 4) for d in plan["doors"]) == 1
    found = furnish(plan, plan["groups"])
    assert not found["dark_kitchen"] and dark_kitchen(plan | {"doors": [d for d in plan["doors"] if not d.get("open")]}, plan["groups"])
    assert len(found["hung"]) == len(plan["doors"]) + len(plan["entrances"]) - 1  # no door leaf there
    shapes = plan_shapes(plan, plan["groups"])
    assert len(shapes["openings"]) == 1 and wide["box"].intersection(plan["walls"]).area < 1e-6


def test_a_wall_moves_until_the_small_room_has_what_it_needs():
    # the bathroom is 1.35 m wide and has no space for everything; the bedroom beside it can spare 10 or 20 cm
    shapes = [rect(0, 0, 9, 4), rect(1.35, 5.5, 7.65, 3), rect(0, 5.5, 1.35, 3), rect(0, 4, 9, 1.5)]
    plan = build_plan(shapes, g("living", "bedroom", "bath", "entry"), None, rename=False)
    done = finished(plan)
    assert 2 in done["furniture"]["missing"]
    better = improve(done)
    assert faults(better["furniture"]) < faults(done["furniture"]) and better["plan"]["complete"]
    assert better["plan"]["outer"].symmetric_difference(plan["outer"]).area < 1e-3                       # the building stays
    assert abs(better["plan"]["area_m2"] - plan["area_m2"]) < 0.02 * plan["area_m2"]
    rooms = better["plan"]["rooms"]
    assert all(a.intersection(b).area < 1e-6 for k, a in enumerate(rooms) for b in rooms[k + 1:])
    assert furnish(better["plan"], better["groups"]) == better["furniture"]                              # what was remembered is what a new look gives
    assert improve(finished(home()))["plan"]["rooms"] == home()["rooms"]                                 # nothing wrong: nothing changes


def test_rooms_that_were_kept_stay_when_walls_move():
    shapes = [rect(0, 0, 9, 4), rect(1.35, 5.5, 7.65, 3), rect(0, 5.5, 1.35, 3), rect(0, 4, 9, 1.5)]
    plan = build_plan(shapes, g("living", "bedroom", "bath", "entry"), None, rename=False)
    for keep in ([1], [2], [0, 1, 3]):
        better = improve(finished(plan) | {"still": keep})
        assert all(better["plan"]["rooms"][i].equals(plan["rooms"][i]) for i in keep)
        assert [d["box"] for d in better["plan"]["doors"] if set(d["rooms"]) & set(keep)] == [d["box"] for d in plan["doors"] if set(d["rooms"]) & set(keep)]


def test_a_short_garage_gets_longer_only_when_the_building_is_not_given():
    plan = home(deep=4.6)
    longer = improve(finished(plan, plan["area_m2"]))
    assert 5 not in longer["furniture"]["missing"] and 0 < longer["plan"]["rooms"][5].area - plan["rooms"][5].area < 3
    fixed = improve(finished(plan))
    assert fixed["plan"]["outer"].symmetric_difference(plan["outer"]).area < 1e-3


def test_moves_and_doors_keep_the_cells_whole():
    plan = home()
    whole = unary_union(plan["cells"]).area
    for i in range(6):
        for cells in wider(plan, i):
            assert unary_union(cells).area == pytest.approx(whole, abs=1e-3) and sum(c.area for c in cells) == pytest.approx(whole, abs=1e-3)
            assert cells[i].area > plan["cells"][i].area
        for other in other_doors(plan, i):
            assert len(other["doors"]) == len(plan["doors"]) and all(d["box"].intersection(other["walls"]).area < 1e-6 for d in other["doors"])


def test_the_closest_plans_are_only_returned_when_none_is_valid(monkeypatch):
    import src.v2.request as R
    types = [{"group": k} for k in g("living", "bedroom", "bath")]
    good = [np.array(r, float) for r in (rect(0, 0, 5, 4), rect(5, 0, 4, 2.5), rect(5, 2.5, 4, 1.5))]
    poor = [np.array(r, float) for r in (rect(0, 0, 7.5, 4), rect(7.5, 0, 1.5, 2), rect(7.5, 2, 1.5, 2))]  # a bedroom of 3 m2, whoever gets which name

    class Lists:
        sample = staticmethod(lambda area, n: {"rooms": types})

    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [poor, good, poor][:len(programs)])
    assert ["broken" in r for r in R.several(None, Lists(), 36.0, 3, 4, 3, ahead=3, longer=0)] == [False]
    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [poor] * len(programs))
    found = R.several(None, Lists(), 36.0, 3, 4, 3, ahead=3, longer=0)
    assert len(found) == 3 and all("size" in r["broken"] and not r["plan"]["complete"] for r in found)


def test_the_only_shower_should_not_be_behind_a_bedroom():
    # two bedrooms; the large bathroom (5) opens only from bedroom 1, the small one off the hall has no space for a shower
    shapes = [rect(0, 0, 10, 4), rect(0, 5.5, 4, 3.4), rect(4, 5.5, 3.6, 3.4), rect(7.6, 5.5, 1.2, 2.0), rect(0, 4, 10, 1.5), rect(0, 8.9, 3, 2.2)]
    plan = build_plan(shapes, g("living", "bedroom", "bedroom", "bath", "entry", "bath"), None, rename=False)
    done = finished(plan)
    assert done["furniture"]["shower_behind"] and "Toilet" in done["furniture"]["names"] and faults(done["furniture"]) == 1
    better = improve(done)
    assert faults(better["furniture"]) == 0 and "Toilet" not in better["furniture"]["names"] and better["plan"]["rooms"][3].area > plan["rooms"][3].area
