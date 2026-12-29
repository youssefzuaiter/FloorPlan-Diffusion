"""Finished plans: walls, doors and entrances (src/v2/build.py)."""

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from src.v2.build import WALL_IN, build_plan, snap_rooms
from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.request import ACCEPT_OUTLINE_SHARE, finish, off_outline


def rect(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def g(*names):
    return [GROUPS.index(n) for n in names]


def pieces(plan):
    """Separate walkable areas: rooms and doors joined where they touch."""
    free = unary_union([r for r in plan["rooms"]] + [d["box"].buffer(0.002, join_style="mitre") for d in plan["doors"]])
    return len(free.geoms) if isinstance(free, MultiPolygon) else 1


def test_a_gap_becomes_one_wall_with_a_door_and_the_area_is_exact():
    plan = build_plan([rect(0, 0, 4, 4), rect(4.15, 0, 3, 4)], g("living", "bedroom"), 28.0)
    assert plan["ok"], plan["why"]
    assert plan["area_m2"] == pytest.approx(28.0, rel=0.005)
    a, b = plan["rooms"]
    assert a.distance(b) == pytest.approx(WALL_IN, abs=0.003)
    assert [d["rooms"] for d in plan["doors"]] == [(0, 1)] and plan["entrances"][0]["room"] == 0


def test_wall_thickness_does_not_scale_with_the_area():
    rooms = [rect(0, 0, 4, 4), rect(4, 0, 3, 4)]
    for area in (14.0, 112.0):
        a, b = build_plan(rooms, g("living", "bedroom"), area)["rooms"]
        assert a.distance(b) == pytest.approx(WALL_IN, abs=0.003)


def test_a_separate_bedroom_is_rejected_but_a_separate_garage_gets_its_own_door():
    rooms = [rect(0, 0, 5, 5), rect(9, 0, 4, 5)]
    bad = build_plan(rooms, g("living", "bedroom"), 45.0)
    assert not bad["ok"] and bad["why"] == "room not reachable" and bad["unreached"] == [1]
    good = build_plan(rooms, g("living", "garage"), 45.0, rename=False)  # as drawn; otherwise it is moved against the home
    assert good["ok"] and sorted(e["room"] for e in good["entrances"]) == [0, 1]


def test_rooms_joined_by_a_wall_too_short_for_a_door_are_rejected():
    assert build_plan([rect(0, 0, 4, 4), rect(4, 3.5, 4, 4)], g("living", "bedroom"), 32.0)["why"] == "room not reachable"


def test_the_hall_is_used_instead_of_walking_through_a_bedroom():
    # bedroom and hall both touch the kitchen; the entrance is in the hall
    plan = build_plan([rect(0, 0, 4, 2), rect(0, 2, 2, 3), rect(2, 2, 2, 5), rect(0, 5, 2, 2)],
                      g("entry", "bedroom", "kitchen", "bath"), 28.0)
    assert plan["ok"] and 2 not in plan["through_private"]


def test_real_homes_rooms_doors_and_walls_never_overlap():
    checked = 0
    for f in load_floors(split="val")[:60]:
        plan = build_plan([r["corners"] for r in f["rooms"]], [r["group"] for r in f["rooms"]], f["area_m2"])
        if not plan["ok"]:
            continue
        checked += 1
        rooms = unary_union(plan["rooms"])
        assert rooms.area == pytest.approx(sum(r.area for r in plan["rooms"]), abs=1e-6)
        assert plan["walls"].intersection(rooms).area < 1e-6
        for d in plan["doors"]:  # a door only cuts the wall between its own two rooms
            assert d["box"].intersection(rooms).area < 1e-4
            assert all(plan["rooms"][i].distance(d["box"]) < 0.003 for i in d["rooms"])
        assert pieces(plan) == len(plan["entrances"])
    assert checked > 40


def test_no_door_onto_a_part_of_a_room_that_vanishes_inside_the_walls():
    # the bath is L-shaped with a 10 cm wide arm: only the arm touches the bedroom, and walls swallow it
    bath = np.array([[4, 0], [7, 0], [7, 3], [4.1, 3], [4.1, 6], [4, 6]], float)
    cells = [rect(0, 3, 4, 3), rect(0, 0, 4, 3), bath]
    plan = build_plan(cells, g("bedroom", "living", "bath"), 33.0)
    assert (0, 2) not in [d["rooms"] for d in plan["doors"]]
    assert not plan["ok"] or pieces(plan) == 1


def test_walls_stay_straight_when_neighbouring_edges_move_differently():
    # the first room's right side is two edges in a row; only the upper one faces a neighbour and moves towards it
    a = np.array([[0, 0], [4, 0], [4.05, 2], [4, 4], [0, 4]], float)
    for c in snap_rooms([Polygon(a), Polygon(rect(4.35, 2, 3, 2))]):
        xy = np.array(c.exterior.coords)
        assert np.all(np.min(np.abs(np.diff(xy, axis=0)), axis=1) < 1e-9)


def test_a_kitchen_behind_the_bathroom_is_not_sensible_unless_another_entrance_fixes_it():
    # hall - bath - kitchen in a row: from the hall, the kitchen is only reached through the bath
    row = [rect(0, 0, 3, 3), rect(3, 0, 3, 3), rect(6, 0, 3, 3)]
    plan = build_plan(row, g("entry", "bath", "kitchen"), 27.0, rename=False)
    assert plan["ok"] and not plan["sensible"]
    # the program solves it by itself: the hall moves to the middle
    plan = build_plan(row, g("entry", "bath", "kitchen"), 27.0)
    assert plan["sensible"] and plan["groups"] == g("bath", "entry", "kitchen")
    # same rooms, but hall and kitchen touch: sensible
    plan = build_plan([row[0], row[2], row[1]], g("entry", "bath", "kitchen"), 27.0)
    assert plan["ok"] and plan["sensible"]


def test_a_request_is_redrawn_until_a_plan_passes_and_failure_is_reported(monkeypatch):
    import src.v2.request as R
    types = [{"group": k} for k in g("living", "bedroom", "bath")]
    good = [rect(0, 0, 5, 4), rect(5, 0, 4, 2.5), rect(5, 2.5, 4, 1.5)]
    apart = [rect(0, 0, 5, 4), rect(12, 0, 4, 2.5), rect(5, 2.5, 4, 1.5)]

    class Lists:
        def sample(self, area, n):
            return {"rooms": types}

    drawn = iter([[apart, good], [good]])
    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: next(drawn))
    a, b = R.fulfil(None, [(36.0, 3), (36.0, 3)], Lists(), max_tries=3)
    assert (a["tries"], b["tries"]) == (2, 1) and len(a["plan"]["rooms"]) == 3
    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [apart])
    bad = R.fulfil(None, [(36.0, 3)], Lists(), max_tries=3)[0]
    # three at a time: the second one passes, and it counts as the second try
    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [apart, good, good][:len(programs)])
    assert R.fulfil(None, [(36.0, 3)], Lists(), max_tries=6, ahead=3)[0]["tries"] == 2
    assert bad["tries"] is None and bad["plan"] is None


def test_several_plans_are_collected_until_there_are_enough(monkeypatch):
    import src.v2.request as R
    types = [{"group": k} for k in g("living", "bedroom", "bath")]
    good = [rect(0, 0, 5, 4), rect(5, 0, 4, 2.5), rect(5, 2.5, 4, 1.5)]
    apart = [rect(0, 0, 5, 4), rect(12, 0, 4, 2.5), rect(5, 2.5, 4, 1.5)]

    class Lists:
        def sample(self, area, n):
            return {"rooms": types}

    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [apart, good, good][:len(programs)])
    ask = lambda want, tries: [r["tries"] for r in R.several(None, Lists(), 36.0, 3, want, tries, ahead=3, longer=0)]
    assert ask(3, 9) == [2, 3, 5] and ask(3, 4) == [2, 3] and ask(1, 9) == [2]


def test_drawing_ahead_gives_the_same_plans(monkeypatch):
    """The next group is drawn while one is checked. Every group must still get its own rooms and its own seed."""
    import src.v2.request as R

    class Lists:
        def __init__(self):
            self.at = 0

        def sample(self, area, n):
            self.at += 1
            return {"rooms": [{"group": 1}, {"group": 2}], "number": self.at}

    monkeypatch.setattr(R, "asked", lambda p: p)
    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [(p["number"], seed) for p in programs])
    monkeypatch.setattr(R, "finish", lambda p, drawn, *a: {"plan": {"wide_hall": False}, "is": (p["number"], drawn)} if p["number"] % 7 == 0 else None)
    both = []
    for side_by_side in (False, True):
        monkeypatch.setattr(R, "SIDE_BY_SIDE", side_by_side)
        both.append([r["is"] for r in R.several(None, Lists(), 36.0, 3, 4, 32, seed=5, ahead=8)])
    assert both[0] == both[1] == [(7, (7, 5)), (14, (14, 8005)), (21, (21, 16005)), (28, (28, 24005))]

    def broken(*a, **k):
        raise RuntimeError("no memory")
    monkeypatch.setattr(R, "generate", broken)
    with pytest.raises(RuntimeError, match="no memory"):  # a fault in the other thread is not lost
        R.several(None, Lists(), 36.0, 3)


def test_plans_in_which_everything_fits_are_shown_first(monkeypatch):
    import src.v2.request as R
    drawn = []
    monkeypatch.setattr(R, "SIDE_BY_SIDE", False)  # so that only the drawings that are needed count
    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: drawn.append(len(programs)) or [None] * len(programs))
    good = {"plan": {"wide_hall": False}}
    monkeypatch.setattr(R, "finish", lambda *a: dict(good))

    class Lists:
        sample = staticmethod(lambda area, rooms: {"rooms": [{"group": 1}, {"group": 2}]})

    ask = lambda faults, **k: [r["tries"] for r in R.several(None, Lists(), 36.0, 3, 4, 32, ahead=8, faults=lambda r: faults(r["tries"]), **k)]
    assert ask(lambda t: 0) == [1, 2, 3, 4] and drawn == [8]                     # nothing wrong: as before
    assert ask(lambda t: t % 2) == [2, 4, 6, 8]                                  # better ones of the same eight come first
    drawn.clear()
    assert ask(lambda t: 3 - (t == 5) - 3 * (t > 20)) == [21, 22, 23, 24] and drawn == [8, 8, 8]  # up to 16 more are drawn for them
    drawn.clear()
    assert ask(lambda t: 2 - (t == 9)) == [9, 1, 2, 3] and drawn == [8, 8, 8]    # and then the best of all are taken



def test_windows_go_on_outside_walls_and_stay_clear_of_the_entrance():
    # living room with the only entrance, a bedroom, and a bath that should get no window
    plan = build_plan([rect(0, 0, 5, 4), rect(5, 0, 4, 4), rect(0, 4, 3, 2)], g("living", "bedroom", "bath"), 42.0)
    assert plan["complete"] and {w["room"] for w in plan["windows"]} == {0, 1}
    rooms = unary_union(plan["rooms"])
    for w in plan["windows"]:
        assert w["box"].intersection(rooms).area < 1e-4
        assert plan["outer"].buffer(0.001).covers(w["box"])
        assert plan["outer"].exterior.intersection(w["box"].buffer(0.002)).length >= 0.59  # reaches the outside
        assert all(w["box"].distance(e["box"]) > 0.19 for e in plan["entrances"])


def test_a_bedroom_without_an_outside_wall_is_not_complete():
    ring = [rect(0, 0, 9, 3), rect(0, 6, 9, 3), rect(0, 3, 3, 3), rect(6, 3, 3, 3), rect(3, 3, 3, 3)]
    plan = build_plan(ring, g("living", "kitchen", "entry", "bath", "bedroom"), 81.0, rename=False)
    assert plan["sensible"] and plan["dark"] == [4] and not plan["complete"]


def test_a_hall_or_a_pinch_point_that_is_too_narrow_to_walk_is_not_complete():
    # living room - hall - bedroom; the hall is 1.4 m wide, then 0.7 m between wall centres (0.58 m clear)
    for wide, ok in ((1.4, True), (0.7, False)):
        plan = build_plan([rect(0, 0, 4, 4), rect(4, 0, wide, 4), rect(4 + wide, 0, 4, 4)], g("living", "entry", "bedroom"),
                          4 * (8 + wide) * 0.93)
        assert plan["sensible"] and not plan["dark"] and plan["complete"] is ok
    # an L-shaped hall that is wide at both ends but has a 60 cm neck in the middle
    neck = np.array([[4, 0], [6, 0], [6, 2], [4.6, 2], [4.6, 3], [6, 3], [6, 5], [4, 5]], float)
    plan = build_plan([rect(0, 0, 4, 2), neck, rect(6, 3, 4, 2)], g("living", "entry", "bedroom"), 21.0)
    assert plan["ok"] and plan["tight"] and not plan["complete"]  # whichever side the entrance is on, the other is cut off


def test_a_door_moves_along_the_wall_to_where_there_is_free_floor():
    # the bath's lower end is only 50 cm deep; a door there would open into the pinched part
    bath = np.array([[4, 0], [4.6, 0], [4.6, 1.2], [6.5, 1.2], [6.5, 4], [4, 4]], float)
    plan = build_plan([rect(0, 0, 4, 4), bath, rect(4.6, -2, 3, 3.2)], g("living", "bath", "storage"), 30.0)
    door = next(d["box"] for d in plan["doors"] if d["rooms"] == (0, 1))
    x1 = door.bounds[2]
    front = Polygon([(x1, door.bounds[1]), (x1 + 0.7, door.bounds[1]), (x1 + 0.7, door.bounds[3]), (x1, door.bounds[3])])
    assert front.difference(plan["rooms"][1]).area < 0.01


# ------------------------------------------------------------------------------------------------ a given outline
OUTER = Polygon([(-5, -3.5), (5, -3.5), (5, 1), (3, 1), (3, 3.5), (-5, 3.5)])
FILLS = [[(-4.6, -3.1), (0, -3.1), (0, 0.8), (-4.6, 0.8)], [(0.1, -3.3), (4.7, -3.3), (4.7, 0.6), (0.1, 0.6)],
         [(-4.8, 0.9), (-1, 0.9), (-1, 3.3), (-4.8, 3.3)], [(-0.9, 0.9), (2.6, 0.9), (2.6, 3.1), (-0.9, 3.1)]]


def test_the_building_gets_exactly_the_given_outline():
    p = build_plan(FILLS, [GROUPS.index(n) for n in ("living", "bedroom", "bath", "entry")], None, outer=OUTER)
    assert p["ok"] and p["outer"].symmetric_difference(OUTER).area < 1e-3
    assert unary_union(p["cells"]).area == pytest.approx(sum(c.area for c in p["cells"]), abs=1e-6)  # no gaps, no overlaps


def test_an_outline_with_a_part_narrower_than_its_walls_is_refused():
    thin = Polygon([(-5, -3.5), (5, -3.5), (5, 3.5), (0.3, 3.5), (0.3, 6), (0, 6), (0, 3.5), (-5, 3.5)])
    assert build_plan(FILLS, [1, 2, 5, 6], None, outer=thin)["why"] == "outline too narrow"


def test_rooms_that_miss_the_outline_are_not_stretched_into_it():
    program = {"rooms": [{"group": g} for g in (1, 2, 5, 6)]}
    half = [np.array(r) * [0.5, 1] for r in FILLS]
    assert off_outline(half, OUTER) > ACCEPT_OUTLINE_SHARE and finish(program, half, 60.0, OUTER) is None
    assert off_outline(FILLS, OUTER) < ACCEPT_OUTLINE_SHARE


# A hall with everything around it, and room for a storage room next to it
HOUSE = [rect(4, 0, 1.5, 6), rect(0, 0, 4, 6), rect(5.5, 0, 4, 3), rect(5.5, 3, 4, 3), rect(3.5, 6, 2, 2)]
HOUSE_ROOMS = ("entry", "living", "kitchen", "bedroom", "bath")


def test_a_detached_storage_room_is_pushed_against_the_home():
    names = g(*HOUSE_ROOMS, "storage")
    plan = build_plan(HOUSE + [rect(10.4, 1, 2, 2)], names, 65.0)  # 0.9 m away
    assert plan["complete"] and plan["joined"] and plan["outer"].geom_type == "Polygon"
    assert sorted(plan["groups"]) == sorted(names) and plan["area_m2"] == pytest.approx(65, rel=0.02)
    assert not build_plan(HOUSE + [rect(10.4, 1, 2, 2)], names, 65.0, rename=False)["complete"]
    # a bedroom that stands apart is a mistake in the drawing: nothing is moved, and the plan is not used
    assert not build_plan(HOUSE + [rect(10.4, 1, 3, 3)], g(*HOUSE_ROOMS, "bedroom"), 70.0)["complete"]


def test_a_storage_room_behind_a_bedroom_gets_its_own_door_from_outside():
    names = g(*HOUSE_ROOMS, "storage")
    plan = build_plan(HOUSE + [rect(9.5, 3.5, 2, 2)], names, 65.0, rename=False)  # it only touches the bedroom
    assert plan["complete"] and [e["room"] for e in plan["entrances"]] == [0, 5]
    assert all(5 not in d["rooms"] for d in plan["doors"])
    # a closet there opens from the bedroom, as usual
    plan = build_plan(HOUSE + [rect(9.5, 3.5, 2, 2)], g(*HOUSE_ROOMS, "closet"), 65.0, rename=False)
    assert plan["complete"] and any(set(d["rooms"]) == {3, 5} for d in plan["doors"]) and len(plan["entrances"]) == 1


def test_a_plan_with_a_large_hall_is_only_used_when_there_is_no_other(monkeypatch):
    import src.v2.request as R
    small = HOUSE
    large = [rect(4, 0, 2.6, 6), rect(0, 0, 4, 6), rect(6.6, 0, 4, 3), rect(6.6, 3, 4, 3), rect(4, 6, 2, 2)]
    types = [{"group": k} for k in g(*HOUSE_ROOMS)]

    class Lists:
        def sample(self, area, n):
            return {"rooms": types}

    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [large, small, large][:len(programs)])
    one = R.fulfil(None, [(62.0, 5)], Lists(), max_tries=3, ahead=3)[0]
    assert one["tries"] == 2 and not one["plan"]["wide_hall"]
    assert [r["tries"] for r in R.several(None, Lists(), 62.0, 5, 4, 3, ahead=3, longer=0)] == [2]
    monkeypatch.setattr(R, "generate", lambda model, programs, seed, device: [large] * len(programs))
    one = R.fulfil(None, [(62.0, 5)], Lists(), max_tries=3, ahead=3)[0]
    assert one["tries"] == 3 and one["plan"]["wide_hall"] and 0.16 < one["plan"]["halls"] <= 0.25
    assert all(r["plan"]["wide_hall"] for r in R.several(None, Lists(), 62.0, 5, 4, 3, ahead=3, longer=0))
