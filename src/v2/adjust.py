"""Small changes to a finished plan in which a room has no space for what it needs: a door in another place, or a wall moved a few centimetres.

Nothing is drawn again, and the changed plan has to pass every check of src/v2/build.py. The outside of the building stays, except that
a garage may get longer in a home of a chosen size (never in a given building). A change only counts when less is wrong with the whole
home afterwards, so what one room gains is never another room's loss."""

from __future__ import annotations

import numpy as np
import shapely
from shapely import set_precision
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from src.v2.build import DOOR, DOOR_MARGIN, GRID, WALK, WALL_IN, _door_box, _finish, _free_spans, _largest, _segments, tight_rooms
from src.v2.data import GROUPS
from src.v2.draw import room_names
from src.v2.furnish import faults, furnish

MOVES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)  # metres a wall moves
CAR_MOVES = (0.2, 0.4, 0.6, 0.8)        # for a garage
MOST = 14                               # changes tried for one room
ROUNDS = 3                              # changes made to one plan


def other_doors(plan: dict, i: int, keep=()) -> list[dict]:
    """The plan with one door of room i in another place along the same wall."""
    half, out = WALL_IN / 2, []
    for d, door in enumerate(plan["doors"]):
        if i not in door["rooms"] or door.get("open") or set(door["rooms"]) & set(keep):
            continue
        a, b = door["rooms"]
        segs = _segments(plan["cells"][a].boundary.intersection(plan["cells"][b].boundary))
        for s in _free_spans(segs, [(half + 0.01, plan["rooms"][a], True), (-half - 0.01, plan["rooms"][b], True)]):
            slack = s["span"] - DOOR - 2 * DOOR_MARGIN
            for shift in {0.0, max(slack, 0.0)} if slack > -1e-6 else ():
                new = _door_box(s | {"at": s["start"] + s["d"] * (DOOR_MARGIN + shift)}, DOOR, half, half)
                if new.intersection(door["box"]).area > 0.8 * new.area:
                    continue
                doors = [*plan["doors"][:d], door | {"box": new}, *plan["doors"][d + 1:]]
                walls = plan["outer"].difference(unary_union(plan["rooms"] + [o["box"] for o in doors + plan["entrances"] + plan["gates"]]))
                if not any(j in tight_rooms(plan["rooms"], doors, plan["entrances"], WALK) for j in (a, b)):
                    out.append(plan | {"doors": doors, "walls": walls})
    return out


def wider(plan: dict, i: int, keep=(), outside: bool = False) -> list[list[Polygon]]:
    """The cells of the plan with one wall of room i moved outwards, into its neighbours. First the moves that leave the other
    rooms their shape, then the ones that cut a corner out of them; small moves before large ones. `outside`: it may be an outside wall too."""
    cells, out = [set_precision(c, 0) for c in plan["cells"]], []  # off the grid for the calculation, and back on it afterwards
    around = unary_union([c for j, c in enumerate(cells) if j != i])
    ring = np.array(cells[i].simplify(0.001).exterior.coords)
    corners = lambda c: len(c.simplify(0.001).exterior.coords)
    outline = lambda cs: shapely.get_num_coordinates(shapely.simplify(unary_union(cs), 0.001))
    before = outline(cells)
    for a, b in zip(ring, ring[1:]):
        long = float(np.hypot(*(b - a)))
        if long < 0.8:
            continue
        n = np.array([(b - a)[1], -(b - a)[0]]) / long
        n = n if not cells[i].buffer(1e-6).contains(box(*np.concatenate([(a + b) / 2 + 0.02 * n - 0.005, (a + b) / 2 + 0.02 * n + 0.005]))) else -n
        for move in CAR_MOVES if GROUPS[plan["groups"][i]] == "garage" else MOVES:
            strip = box(*np.minimum(np.minimum(a, b), np.minimum(a, b) + move * n), *np.maximum(np.maximum(a, b), np.maximum(a, b) + move * n))
            beyond = strip.difference(around).area > 1e-4
            if beyond and not outside:
                break
            hit = [j for j, c in enumerate(cells) if j != i and c.intersection(strip).area > 1e-6]
            new = [_largest(c.difference(strip)) if j in hit else c for j, c in enumerate(cells)]
            if any(j in keep for j in hit) or any(new[j] is None or abs(new[j].area + cells[j].intersection(strip).area - cells[j].area) > 1e-4 for j in hit):
                break
            new[i] = _largest(cells[i].union(strip))
            out.append((sum(corners(new[j]) - corners(cells[j]) for j in (*hit, i)) + (outline(new) - before if beyond else 0), move, [_largest(set_precision(c, GRID)) for c in new]))
    return [new for _, _, new in sorted(out, key=lambda o: o[:2])]


def improve(done: dict) -> dict:
    """A finished plan of `several` (src/v2/request.py) with its furniture -> the same or a better one."""
    groups, keep, known = done["groups"], done.get("still", ()), {}
    area = None if done.get("fixed") else done["area"]  # the outside of a given building never changes
    for _ in range(ROUNDS):
        plan, before, best = done["plan"], faults(done["furniture"]), None
        poor = sorted(done["furniture"]["missing"])
        more = {"living"} if done["furniture"]["small_living"] else set()
        more |= {"bath"} if done["furniture"]["shower_behind"] else set()  # the one off the hall may become large enough for a shower
        for i in [*poor, *(i for i, g in enumerate(groups) if GROUPS[g] in more and i not in poor)]:
            tries = [] if i in keep else [*(other_doors(plan, i, keep) if i in poor else []), *wider(plan, i, keep, area is not None and GROUPS[groups[i]] == "garage")]
            for new in tries[:MOST]:
                if isinstance(new, list):
                    new = _finish(new, groups, area, keep=keep)
                    if not new["complete"] or new["wide_hall"] > plan["wide_hall"]:
                        continue
                    new["names"] = room_names(groups, new, done["types"])
                f = furnish(new, groups, known)
                if faults(f) < before:
                    best = new, f
                    break
            if best:
                break
        if best is None:
            break
        done = done | {"plan": plan | best[0], "furniture": best[1], "adjusted": done.get("adjusted", 0) + 1}
        if faults(best[1]) == 0:
            break
    return done
