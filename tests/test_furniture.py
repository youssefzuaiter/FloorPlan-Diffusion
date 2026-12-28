"""Furniture of the v2 app: where it stands, what is said about it, and the same pieces in every file."""

import ezdxf
import numpy as np
import pytest
from ezdxf import bbox
from shapely.geometry import Polygon, box

from src.v2.build import build_plan
from src.v2.data import GROUPS
from src.v2.doors import hang
from src.v2.draw import draw_plan
from src.v2.export import plan_shapes, save_dxf
from src.v2.furnish import DOOR_CLEAR, Item, faults, furnish, in_words
from src.v2.furniture import KINDS
from src.v2.mesh import SILL_M, build_scene

G = [GROUPS.index(n) for n in ("living", "bedroom", "bath", "entry", "kitchen")]
SHAPES = [[[0, 0], [5, 0], [5, 4], [0, 4]], [[5, 0], [9, 0], [9, 4], [5, 4]], [[0, 4], [3, 4], [3, 6.2], [0, 6.2]], [[3, 4], [6, 4], [6, 6.2], [3, 6.2]],
          [[6, 4], [9, 4], [9, 6.2], [6, 6.2]]]


@pytest.fixture(scope="module")
def home():
    plan = build_plan(SHAPES, G, 51.0)
    assert plan["ok"], plan["why"]
    return plan, plan["groups"], furnish(plan, plan["groups"])


def test_every_piece_stands_free_in_its_room(home):
    plan, _, found = home
    boxes = [box(*i.box) for i in found["items"]]
    assert len(boxes) > 12
    for i, b in zip(found["items"], boxes):
        assert b.difference(plan["rooms"][i.room]).area < 0.01, i.kind
        assert abs(b.area - KINDS[i.kind].w * KINDS[i.kind].d) < 1e-6
    for k, a in enumerate(boxes):
        assert all(a.intersection(b).area < 0.01 for b in boxes[k + 1:])


def test_doors_open_and_windows_stay_clear(home):
    plan, _, found = home
    for i in found["items"]:
        b = box(*i.box)
        for o, hinge, shut, wide in hang(plan | {"hung": found["hung"]}):
            assert b.intersection(Polygon([hinge, shut, shut + wide - hinge, wide])).area < 0.01, (i.kind, "door")
            assert b.distance(o["box"]) > 0.05 or b.intersection(o["box"].buffer(DOOR_CLEAR - 0.05, cap_style="flat")).area < 0.6
        if i.of.h > SILL_M + 0.1:
            assert all(b.distance(w["box"]) > 0.05 for w in plan["windows"] if w["room"] == i.room), (i.kind, "window")


def test_a_home_gets_what_it_needs_and_a_tiny_room_says_what_is_missing(home):
    plan, groups, found = home
    kinds = {i.kind for i in found["items"]}
    assert {"double bed", "toilet", "stove", "sink"} <= kinds and found["missing"] == {}
    room = next(i for i, g in enumerate(groups) if GROUPS[g] == "bedroom")
    assert in_words(found["items"], found["missing"], room)[0].startswith("Double bed")
    small = [SHAPES[0], SHAPES[1], [[0, 4], [1.2, 4], [1.2, 6.2], [0, 6.2]], [[1.2, 4], [6, 4], [6, 6.2], [1.2, 6.2]], SHAPES[4]]
    tight = build_plan(small, G, 51.0, rename=False)  # else the builder gives the bathroom a better room
    bath = next(i for i, g in enumerate(tight["groups"]) if GROUPS[g] == "bath")
    poor = furnish(tight, tight["groups"])
    assert "No space for" in in_words(poor["items"], poor["missing"], bath)[1]


def test_the_same_plan_always_gets_the_same_furniture_and_stays_unchanged(home):
    plan, groups, found = home
    before = plan["outer"].wkt, [r.wkt for r in plan["rooms"]]
    assert furnish(plan, groups) == found and before == (plan["outer"].wkt, [r.wkt for r in plan["rooms"]])


def test_turning_a_piece_keeps_its_left_and_right():
    for nx, ny in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        i = Item("bathtub", 0, 2.0, 3.0, nx, ny)
        o, x, y = (np.array(i.at(*c)) for c in ((0, 0), (1, 0), (0, 1)))
        assert np.allclose(y - o, (nx, ny)) and np.isclose(np.linalg.det(np.array([x - o, y - o])), 1)


def test_all_files_show_the_pieces_at_the_same_place(home, tmp_path):
    plan, groups, found = home
    items = found["items"]
    assert np.abs(np.asarray(draw_plan(plan, groups, items), int) - np.asarray(draw_plan(plan, groups), int)).max() > 50
    x0, y0, x1, y1 = plan["outer"].bounds
    doc = ezdxf.readfile(save_dxf(plan, groups, tmp_path / "a.dxf", items))
    refs = doc.modelspace().query('INSERT[layer=="FURNITURE"]')
    assert len(refs) == len(items) and not doc.audit().errors
    shapes = plan_shapes(plan, groups, items)["furniture"]
    for ref, i, s in zip(refs, items, shapes):
        a, b = i.box, bbox.extents([ref])
        want = np.array([a[0] - x0, y1 - a[3], a[2] - x0, y1 - a[1]])
        assert np.allclose([b.extmin.x, b.extmin.y, b.extmax.x, b.extmax.y], want * 1000, atol=2), i.kind
        low, high = np.min([p[1:3] for p in s["parts"]], 0), np.max([p[4:6] for p in s["parts"]], 0)
        assert (low >= want[:2] - 0.05).all() and (high <= want[2:] + 0.05).all(), i.kind
    assert not ezdxf.readfile(save_dxf(plan, groups, tmp_path / "b.dxf")).modelspace().query('INSERT[layer=="FURNITURE"]')
    names = set(build_scene(plan, groups, furniture=items).geometry) - set(build_scene(plan, groups).geometry)
    assert names and all(n.startswith("furniture") for n in names)


def baths(*sizes):
    """A hall with bathrooms (width, depth) above it, each with a door to the hall."""
    from tests.test_doors import W, home as rooms_of
    rooms, doors, x = [], [], 0.0
    for k, (w, d) in enumerate(sizes, 1):
        rooms.append((x, -d - 2 * W, x + w, -2 * W))
        doors.append(((0, k), x + 0.5, -W, True))
        x += w + 2 * W
    plan = rooms_of([(0, 0, x, 2), *rooms], doors)
    return plan, [GROUPS.index("entry"), *[GROUPS.index("bath")] * len(sizes)]


def test_a_second_bathroom_without_space_for_a_shower_is_a_toilet():
    got = furnish(*baths((2.4, 2.4), (1.3, 1.65)))
    assert got["names"][1:] == ["Bathroom", "Toilet"] and got["missing"] == {}
    assert {i.kind for i in got["items"] if i.room == 2} >= {"toilet"}
    assert in_words(got["items"], got["missing"], 2)[1] == ""


def test_the_only_bathroom_never_becomes_a_toilet():
    got = furnish(*baths((1.3, 1.65)))
    assert got["names"][1] == "Bathroom" and "a shower" in got["missing"][1]


def test_a_home_in_which_no_bathroom_has_a_shower_says_so():
    got = furnish(*baths((0.95, 1.5), (1.0, 1.55)))  # both small enough to be called toilets
    assert got["names"][1:] == ["Toilet", "Bathroom"] and "a shower" in got["missing"][2]


def test_the_new_names_stay_the_same_the_next_time():
    plan, groups = baths((2.4, 2.4), (1.3, 1.65))
    got = furnish(plan, groups)
    assert furnish(plan | {"names": got["names"], "hung": got["hung"]}, groups) == got


def test_a_small_living_room_and_doors_that_hit_count_as_faults(home):
    plan, groups, found = home
    assert found["doors_hit"] == 0 and not found["small_living"] and faults(found) == 0
    assert faults({"missing": {1: ["a toilet", "a shower"]}, "doors_hit": 1, "small_living": True, "dark_kitchen": True, "shower_behind": True}) == 6
