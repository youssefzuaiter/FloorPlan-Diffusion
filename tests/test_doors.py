"""Which way the doors open (src/v2/doors.py): all doors of a home together, so that they don't hit each other."""

import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from src.v2.build import build_plan
from src.v2.data import GROUPS
from src.v2.doors import Doors, hang, hits
from src.v2.export import plan_shapes
from src.v2.furnish import furnish

W = 0.06  # half a wall


def home(rooms, doors, entrances=()):
    """Rooms (x0, y0, x1, y1); doors ((room, room), x, y, along x?) 0.8 m wide, in the middle of a wall 12 cm thick."""
    shape = lambda x, y, flat, wide: box(x - wide / 2, y - W, x + wide / 2, y + W) if flat else box(x - W, y - wide / 2, x + W, y + wide / 2)
    rooms = [box(*r) for r in rooms]
    return {"rooms": rooms, "outer": unary_union(rooms).buffer(2 * W, join_style="mitre").buffer(0), "windows": [],
            "doors": [{"rooms": r, "box": shape(x, y, flat, 0.8)} for r, x, y, flat in doors],
            "entrances": [{"room": r, "box": shape(x, y, flat, 0.9)} for r, x, y, flat in entrances]}


def into(swing, plan):
    """The room a door opens into, None for outwards."""
    _, hinge, shut, wide = swing
    p = Polygon([hinge, shut, shut + wide - hinge, wide]).centroid
    return next((i for i, r in enumerate(plan["rooms"]) if r.contains(p)), None)


def test_two_doors_in_the_corner_of_a_hall_do_not_hit_each_other():
    # hall 0 (small) with doors to 1 above and 2 on the right, both next to the same corner
    plan = home([(0, 0, 2, 2), (0, -4.12, 4, -.12), (2.12, 0, 6, 4)], [((0, 1), 1.5, -W, True), ((0, 2), 2 + W, .5, False)])
    swings = hang(plan)
    assert hits(swings) == 0 and [into(s, plan) for s in swings].count(0) >= 1  # one of them may still open into the hall


def test_a_door_that_is_in_nobodys_way_opens_into_the_smaller_room_with_its_hinge_at_the_corner():
    plan = home([(0, 0, 2, 2), (2.12, 0, 6, 4)], [((0, 1), 2 + W, .5, False)])
    (swing,) = hang(plan)
    assert into(swing, plan) == 0 and swing[1][1] == pytest.approx(.1)  # the end nearest the corner


def test_a_front_door_opens_inwards_unless_there_is_no_space():
    assert into(hang(home([(0, 0, 2, 2)], [], [(0, -W, 1, False)]))[0], home([(0, 0, 2, 2)], [])) == 0
    narrow = home([(0, 0, .7, 3)], [], [(0, -W, 1, False)])
    assert into(hang(narrow)[0], narrow) is None


def test_the_drawing_the_cad_file_and_the_furniture_use_the_same_doors():
    plan = home([(0, 0, 2, 2), (0, -4.12, 4, -.12), (2.12, 0, 6, 4)], [((0, 1), 1.5, -W, True), ((0, 2), 2 + W, .5, False)])
    groups = [GROUPS.index(k) for k in ("entry", "bedroom", "living")]
    x0, _, _, y1 = plan["outer"].bounds
    for (_, hinge, shut, wide), d in zip(hang(plan), plan_shapes(plan, groups)["doors"]):
        for p, q in ((hinge, d["hinge"]), (shut, d["shut"]), (wide, d["open"])):
            assert (p[0] - x0, y1 - p[1]) == pytest.approx(q, abs=1e-3)


def test_a_small_bathroom_gets_its_toilet_when_the_door_can_open_the_other_way():
    plan = home([(0, 0, 1.5, 2.1), (1.62, 0, 6, 4)], [((0, 1), 1.56, .5, False)])
    groups = [GROUPS.index("bath"), GROUPS.index("entry")]
    assert furnish(plan | {"hung": Doors(plan).best}, groups)["missing"] == {0: ["a toilet"]}
    got = furnish(plan, groups)
    assert got["missing"] == {}
    (swing,) = hang(plan | {"hung": got["hung"]})
    assert into(swing, plan) == 1 and into(hang(plan)[0], plan) == 0
    assert furnish(plan | {"hung": got["hung"]}, groups) == got  # the same doors again, so the same furniture


def test_no_door_of_a_real_plan_changes_when_nothing_hits():
    shapes = [[[0, 0], [5, 0], [5, 4], [0, 4]], [[5, 0], [9, 0], [9, 4], [5, 4]], [[0, 4], [3, 4], [3, 6], [0, 6]], [[3, 4], [9, 4], [9, 6], [3, 6]]]
    plan = build_plan(shapes, [GROUPS.index(n) for n in ("living", "bedroom", "bath", "entry")], 54.0)
    swings = hang(plan)
    assert hits(swings) == 0
    for s in swings:
        if "rooms" in s[0]:
            assert into(s, plan) == min(s[0]["rooms"], key=lambda i: plan["rooms"][i].area)
