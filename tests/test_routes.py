"""Hallway rules, room names and hallway extensions (src/v2/routes.py, src/v2/build.py, src/v2/draw.py)."""

import numpy as np
import pytest

from shapely.geometry import Polygon

from src.v2.build import HALL_WIDTH, build_plan, pinched
from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.draw import room_names
from src.v2.routes import HALL_ASK, front_door, name_rooms, neighbours, odd_sizes, off_hall
from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler


def g(*names):
    return [GROUPS.index(n) for n in names]


def rect(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


#        0        1         2          3         4       5
HOME = ["entry", "living", "kitchen", "bedroom", "bath", "closet"]


@pytest.mark.parametrize("parent, wrong", [
    ({1: 0, 2: 1, 3: 0, 4: 0, 5: 3}, []),       # everything off the hall, kitchen off the living room, closet in the bedroom
    ({1: 0, 2: 0, 3: 1, 4: 0, 5: 0}, [3]),      # bedroom through the living room
    ({1: 0, 2: 0, 3: 0, 4: 5, 5: 0}, [4]),      # bathroom through the closet
    ({1: 0, 2: 0, 3: 0, 4: 3, 5: 0}, [4]),      # the only bathroom is inside the bedroom
    ({1: 2, 2: 0, 3: 0, 4: 0, 5: 0}, [1]),      # living room through the kitchen
])
def test_rooms_that_do_not_open_from_the_hall_are_found(parent, wrong):
    assert off_hall(HOME, 0, parent) == wrong


def test_the_front_door_leads_into_a_hall_and_all_halls_are_joined():
    assert 1 in off_hall(HOME, 1, {0: 1, 2: 0, 3: 0, 4: 0, 5: 0})
    two = HOME + ["entry"]
    assert off_hall(two, 0, {1: 0, 6: 1, 2: 6, 3: 6, 4: 6, 5: 6}) == [6]  # hall - living room - second hall
    assert off_hall(two, 0, {1: 0, 6: 0, 2: 6, 3: 6, 4: 6, 5: 6}) == []


def test_a_second_bathroom_may_be_inside_a_bedroom_and_small_homes_need_no_hall():
    assert off_hall(HOME + ["bath"], 0, {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 3}) == []
    assert off_hall(["living", "bedroom", "bath"], 0, {1: 0, 2: 0}) == []


def test_no_bathroom_is_reached_only_through_another_bathroom():
    assert off_hall(HOME + ["bath"], 0, {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 4}) == [6]
    assert off_hall(["living", "kitchen", "bath", "bath"], 0, {1: 0, 2: 0, 3: 2}) == [3]
    links = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (4, 6), (3, 6)]  # the second bathroom touches the first one and the bedroom
    _, _, prev, _ = front_door(range(7), neighbours(range(7), links, HOME + ["bath"]), {0}, HOME + ["bath"])
    assert prev[6] == 3


def test_in_a_small_home_the_bathroom_does_not_open_only_from_the_kitchen():
    four = ["living", "kitchen", "bedroom", "bath"]
    assert off_hall(four, 0, {1: 0, 2: 0, 3: 1}) == [3] and off_hall(four, 0, {1: 0, 2: 1, 3: 0}) == [2]
    assert off_hall(four, 0, {1: 0, 2: 0, 3: 0}) == []
    # living room - kitchen and closet - and the bathroom only touches the kitchen: closet and bathroom swap names
    plan = build_plan([rect(0, 2.5, 4, 3), rect(0, 0, 4.5, 2.5), rect(4, 2.5, 1.5, 3), rect(4.5, 0, 1.5, 2.5)], g("living", "kitchen", "closet", "bath"), 27.0)
    assert plan["complete"] and [GROUPS[x] for x in plan["groups"]] == ["living", "kitchen", "bath", "closet"]


def test_small_homes_are_judged_by_the_size_of_small_homes():
    four, wide = ["living", "bedroom", "kitchen", "bath"], [3.0] * 4
    assert odd_sizes(four, [10, 6.5, 3.5, 2.5], wide) == []            # 5.6 m2 per room: usual for such a small home
    assert odd_sizes(four, [30, 6.5, 3.5, 2.5], wide) == [1, 2]        # the same bedroom and kitchen in a 42 m2 home
    assert odd_sizes(four, [8, 6.5, 3.5, 2.5], wide) == [0]


def test_a_bedroom_door_goes_to_the_hall_when_it_touches_both_hall_and_living_room():
    links = [(0, 1), (0, 3), (1, 3), (0, 2), (0, 4), (3, 5)]
    root, _, prev, _ = front_door(range(6), neighbours(range(6), links, HOME), {0, 1}, HOME)
    assert root == 0 and prev[3] == 0


def test_tiny_living_rooms_and_huge_halls_are_odd_but_a_small_toilet_is_fine():
    wide = [3.0] * 6
    assert odd_sizes(HOME, [8, 18, 9, 11, 4, 2], wide) == []
    assert odd_sizes(HOME, [5, 2.7, 9, 11, 4, 2], wide) == [1]
    assert odd_sizes(HOME, [30, 18, 9, 11, 4, 2], wide) == [0]
    assert odd_sizes(HOME + ["bath"], [8, 18, 9, 11, 4, 2, 1.4], wide + [0.9]) == []
    assert odd_sizes(HOME + ["entry"], [6, 18, 9, 11, 4, 2, 5], wide + [2.0]) == [0]  # two halls that are too large together


# A hall with a bathroom, bedroom, living room and kitchen around it
AROUND = [rect(4, 0, 1.5, 6), rect(0, 0, 4, 6), rect(5.5, 0, 4, 3), rect(5.5, 3, 4, 3), rect(3.5, 6, 2, 2)]


def test_names_are_swapped_until_the_home_makes_sense():
    good = build_plan(AROUND, g("entry", "living", "kitchen", "bedroom", "bath"), 61.0)
    assert good["complete"] and good["take"] == [0, 1, 2, 3, 4]
    # the same shapes with hall and bathroom called the wrong way round
    fixed = build_plan(AROUND, g("bath", "living", "kitchen", "bedroom", "entry"), 61.0)
    assert fixed["complete"] and fixed["groups"][0] == g("entry")[0] and fixed["groups"][4] == g("bath")[0]
    assert sorted(fixed["groups"]) == sorted(g("bath", "living", "kitchen", "bedroom", "entry"))
    assert not build_plan(AROUND, g("bath", "living", "kitchen", "bedroom", "entry"), 61.0, rename=False)["complete"]


def test_the_living_room_stays_larger_than_the_bedrooms_when_that_costs_nothing():
    # hall 0 with every other room around it; room 1 is the living room with 14 m2, bedroom 2 has 20 m2
    links = [(0, i) for i in range(1, 8)]
    name = ["entry", "living", "bedroom", "bedroom", "kitchen", "bath", "closet", "storage"]
    area = [8.0, 14.0, 20.0, 11.0, 9.0, 5.0, 3.0, 3.0]
    take = name_rooms(name, links, set(range(8)), set(range(8)), area, [2.0, 3.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.5])
    assert take == [0, 2, 1, 3, 4, 5, 6, 7]
    assert name_rooms(name, links, set(range(8)), set(range(8)), area, [2.0, 3.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.5], keep={2}) == list(range(8))
    assert name_rooms(name, links, set(range(8)), {0, 1, 3, 4}, area, [2.0, 3.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.5])[2] != 1  # not without a window


def test_a_hall_is_extended_to_a_bedroom_it_does_not_reach():
    # hall at the front, the second bedroom at the back behind a large living room
    home = [rect(5, 0, 2, 4), rect(0, 0, 5, 8), rect(7, 2, 4, 2), rect(5, 4, 6, 4), rect(7, 0, 4, 2), rect(0, 8, 11, 3)]
    names = g("entry", "living", "kitchen", "bedroom", "bath", "bedroom")
    area = 40 + 8 + 8 + 24 + 8 + 33
    assert build_plan(home, names, area, rename=False)["off_hall"]
    plan = build_plan(home, names, area)
    assert plan["complete"] and plan["hall_added"] and sorted(plan["groups"]) == sorted(names)
    assert plan["area_m2"] == pytest.approx(area, rel=0.01)
    hall = plan["rooms"][plan["groups"].index(g("entry")[0])]
    assert not hall.buffer(-(HALL_WIDTH - 0.1) / 2, join_style="mitre").is_empty
    for i, group in enumerate(plan["groups"]):
        if GROUPS[group] == "bedroom":
            assert any(set(d["rooms"]) == {i, plan["groups"].index(g("entry")[0])} for d in plan["doors"])


def test_a_room_with_a_sealed_off_corner_is_found():
    # found by version 1's reader in the validation run of 23 Dec 2026: 0.7 m2 of hall behind a gap of a few millimetres
    assert pinched(Polygon([(0, 0), (3, 0), (3, 2.99), (3.9, 2.99), (3.9, 3.8), (2.99, 3.8), (2.99, 3), (0, 3)]))
    assert not pinched(Polygon([(0, 0), (3, 0), (3, 2), (4, 2), (4, 4), (2, 4), (2, 3), (0, 3)]))  # an ordinary L-shape


def test_every_room_list_has_a_hall_and_no_unnamed_room():
    sampler, need = RoomProgramSampler(load_floors(split="train"), seed=0), set(g("entry", "living", "kitchen", "bedroom", "bath"))
    for f in load_floors(split="val"):
        groups = [r["group"] for r in sampler.sample(f["area_m2"], len(f["rooms"]))["rooms"]]
        assert g("other")[0] not in groups
        assert len(groups) < 5 or need <= set(groups) | (set(g("bedroom")) if f["area_m2"] / len(groups) < 6.5 else set())


def test_halls_toilets_and_saunas_get_their_own_names():
    groups = g("entry", "entry", "bath", "bath", "bath", "living")
    plan = {"entrances": [{"room": 1}], "rooms": [rect_(8), rect_(3), rect_(5), rect_(1.5), rect_(4), rect_(20)],
            "doors": [{"rooms": (0, 2)}, {"rooms": (0, 3)}, {"rooms": (2, 4)}, {"rooms": (0, 1)}, {"rooms": (0, 5)}]}
    assert room_names(groups, plan, ["Entry", "DraughtLobby", "Bath", "Bath", "Sauna", "LivingRoom"]) == \
        ["Hallway", "Entrance hall", "Bathroom", "Toilet", "Sauna", "Studio room"]
    assert room_names(g("living")) == ["Studio"] and room_names(g("living", "bath")) == ["Studio room", "Bathroom"]


def rect_(area):
    from shapely.geometry import box
    return box(0, 0, area, 1)


def test_chosen_rooms_are_exactly_the_rooms_in_the_list():
    from collections import Counter
    chosen = ChosenRoomsSampler(RoomProgramSampler(load_floors(split="train")))
    for area, wish in ((90, {"bedroom": 2, "bath": 1, "closet": 1}), (150, {"bedroom": 5, "bath": 3, "closet": 3, "storage": 2, "dining": 1, "utility": 1, "garage": 1}),
                       (45, {"bedroom": 0, "bath": 1, "closet": 1}), (70, {"bedroom": 1, "bath": 2, "utility": 1})):
        for _ in range(10):
            p = chosen.sample(area, wish)
            have = Counter(GROUPS[r["group"]] for r in p["rooms"])
            halls = have.pop("entry")
            assert 1 <= halls <= 2 and have == Counter({k: v for k, v in chosen.full_wish(wish).items() if v})
            assert sum(r["area_m2"] for r in p["rooms"]) == pytest.approx(area)
            assert sum(r["area_m2"] for r in p["rooms"] if r["group"] == g("entry")[0]) <= HALL_ASK * area + 1e-6
        low, high = chosen.usual_area(wish)
        assert 20 < low < high < 300
    for wrong in ({"bedroom": 9}, {"pool": 1}, {"bath": 0}, {"bedroom": 0, "bath": 1}):
        with pytest.raises(ValueError):
            chosen.sample(80, wrong)


def test_a_garage_keeps_its_size_in_a_small_home():
    floors = [{"plan": str(i), "floor": "1", "area_m2": 150.0 + i, "rooms": [{"group": g(k)[0], "type": "", "area_m2": a, "corners": [[0, 0]] * 4} for k, a in
              (("living", 40.0), ("kitchen", 18.0), ("entry", 16.0), ("bedroom", 22.0), ("bedroom", 20.0), ("bath", 8.0), ("closet", 3.0), ("closet", 3.0), ("garage", 20.0 + i))]} for i in range(3)]
    lists, wish = ChosenRoomsSampler(RoomProgramSampler(floors, hall=False)), {"bedroom": 2, "bath": 1, "closet": 2, "garage": 1}
    size = lambda p: {GROUPS[r["group"]]: r["area_m2"] for r in p["rooms"]}
    for area in (75, 100, 150):
        p = lists.sample(area, wish)
        assert 18 <= size(p)["garage"] <= 25 and sum(r["area_m2"] for r in p["rooms"]) == pytest.approx(area)
    tiny = size(lists.sample(50, wish))
    assert tiny["garage"] == pytest.approx(0.3 * 50)  # the rest of the home needs space too
    without = size(lists.sample(80, wish | {"garage": 0}))
    assert without["living"] / without["kitchen"] == pytest.approx(40 / 18) and without["living"] == pytest.approx(40 * 80 / 130)  # the others shrink with the home


def test_a_bathroom_or_closet_is_never_as_large_as_a_living_room():
    names, wide = ["living", "bedroom", "entry", "kitchen", "bath", "closet"], [3.0] * 6
    assert odd_sizes(names, [23, 14, 8, 7, 4, 3], wide) == []
    assert odd_sizes(names, [23, 14, 8, 7, 4, 19], wide) == [5] and odd_sizes(names, [23, 14, 16, 12, 52, 3], wide) == [4]
