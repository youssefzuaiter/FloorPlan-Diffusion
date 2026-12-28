"""Answer "area + number of rooms" with a finished plan: draw, repair, build walls and doors, check, redraw if needed."""

from __future__ import annotations

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

from src.v2.build import WALL_OUT, build_plan, frame_of
from src.v2.data import MAX_CORNERS
from src.v2.draw import room_names
from src.v2.outline import MAX_OUTLINE, ring
from src.v2.sample import ACCEPT_OVERLAP_SHARE, ACCEPT_REPAIR_SHARE, WALL_BRIDGE_M, RoomProgramSampler, evaluate_layout, generate

MAX_TRIES = 32
MORE = 2         # groups of plans drawn on top when fewer than asked for are without a fault (`several`)
ROOMS_SHARE = 0.957        # of the space inside the outside walls: rooms, without the inside walls (median of the training homes)
KEEP_AREA_TOL = 0.05       # with kept rooms nothing is scaled, so the area may be this much off
KEEP_ASK = 1.1             # the other rooms are asked this much larger: finished homes came out 7 % too small (docs/v2_keep_rooms.md)
ACCEPT_OUTLINE_SHARE = 0.10  # the drawn rooms may leave out, or stick out by, this share of a given outline


def inside_of(outer: Polygon) -> Polygon:
    """The space inside the outside walls: this outline is what the model gets."""
    return outer.buffer(-WALL_OUT, join_style="mitre")


def off_outline(polys: list, outer: Polygon) -> float:
    """How badly drawn rooms fit an outline: the larger of the share left empty and the share outside."""
    inner = inside_of(outer)
    solid = unary_union([Polygon(p).buffer(WALL_BRIDGE_M / 2, join_style="mitre") for p in polys if len(p) > 2])
    solid = solid.buffer(-WALL_BRIDGE_M / 2, join_style="mitre")
    return max(inner.difference(solid).area, solid.difference(inner).area) / inner.area


def finish(program: dict, drawn: list, area: float, outer: Polygon | None = None) -> dict | None:
    """One drawing -> a finished plan, or None when it breaks a rule. With `outer`, the building gets exactly that outline."""
    layout = evaluate_layout(drawn, area, len(program["rooms"]))
    groups = [r["group"] for r in program["rooms"]]
    keep = {i: Polygon(r["keep"]) for i, r in enumerate(program["rooms"]) if "keep" in r}
    if outer is not None or keep:  # nothing is scaled: the rooms have to fit the outline, or the kept rooms, as they were drawn
        layout["polygons_m"] = [[[x / layout["scale"], y / layout["scale"]] for x, y in p] for p in layout["polygons_m"]]
    if outer is not None:
        if not (layout["rooms_exact"] and layout["overlap_m2"] <= ACCEPT_OVERLAP_SHARE * area and layout["repair_change_m2"] <= ACCEPT_REPAIR_SHARE * area
                and off_outline(layout["polygons_m"], outer) <= ACCEPT_OUTLINE_SHARE):
            return None
    elif not layout["accepted"]:
        return None
    plan = build_plan(layout["polygons_m"], groups, area, outer=outer, keep=keep)
    if not plan["complete"] or any(plan["cells"][i].symmetric_difference(c).area > 0.01 * c.area for i, c in keep.items()) \
            or (keep and abs(plan["area_m2"] - area) > KEEP_AREA_TOL * area):
        return None
    types = [program["rooms"][j].get("type", "") for j in plan["take"]]  # rooms may have swapped names
    plan["names"] = room_names(plan["groups"], plan, types)
    return {"plan": plan, "groups": plan["groups"], "asked": groups, "types": types, "polygons_m": layout["polygons_m"], "drawn": drawn}


def around(done: dict, keep: list[int]) -> tuple[dict, Polygon | None]:
    """The program for new plans in which some rooms of a finished plan stay as they are: name, place and walls. The outside of the
    building stays too: it comes second, and is None when the model can't be given it (several blocks, or too many corners).
    The whole plan is moved so that its middle is at (0, 0), as in the training homes, unless it already filled an outline."""
    rooms, outer, (x0, y0, x1, y1) = [], done.get("outer"), unary_union(done["plan"]["rooms"]).bounds
    move = np.array([0.0, 0.0]) if outer is not None else -np.array([x0 + x1, y0 + y1]) / 2
    if outer is None:
        own = translate(done["plan"]["outer"], *move)
        usable = isinstance(own, Polygon) and not own.interiors and frame_of(own) is not None
        outer = own if usable and len(ring(inside_of(own))) <= MAX_OUTLINE else None
    for i, (room, cell, group, kind, was) in enumerate(zip(done["plan"]["rooms"], done["plan"]["cells"], done["groups"], done["types"], done["drawn"])):
        r = {"group": group, "type": kind, "area_m2": room.area, "corners": (np.asarray(was) + move).tolist()}
        if i in keep:
            c = ring(Polygon(room.exterior).simplify(0.001))  # starts at the corner the model started with: it is used to one order
            c = np.roll(c, -int(np.argmin(np.hypot(*(c - np.asarray(was)[0]).T))), axis=0)
            r |= {"corners": (c + move).tolist() if len(c) <= MAX_CORNERS else r["corners"], "keep": (np.array(cell.exterior.coords) + move).tolist()}
        rooms.append(r)
    return {"area_m2": sum(r["area_m2"] for r in rooms), "rooms": rooms} | ({} if outer is None else {"outline": ring(inside_of(outer)).tolist()}), outer


def asked(program: dict) -> dict:
    """What the model is told. Around kept rooms nothing is scaled afterwards, so it has to aim a bit higher (an outline fixes the size)."""
    if "outline" in program or not any("keep" in r for r in program["rooms"]):
        return program
    rooms = [r if "keep" in r else r | {"area_m2": KEEP_ASK * r["area_m2"]} for r in program["rooms"]]
    return program | {"area_m2": program["area_m2"] + sum(r["area_m2"] for r in rooms) - sum(r["area_m2"] for r in program["rooms"]), "rooms": rooms}


def fulfil(model, requests: list[tuple[float, int]], sampler: RoomProgramSampler, max_tries: int = MAX_TRIES,
           seed: int = 0, device: str = "cpu", batch: int = 54, on_try=None, ahead: int = 1) -> list[dict]:
    """One result per (area_m2, rooms): the first plan that passes every rule (`complete` in src/v2/build.py), and the try it
    came from. `asked` = the room groups given to the model, `groups` = what the finished rooms are. on_try(t) is called
    before try t (from 1). `ahead` plans are drawn at the same time for every request: four take about as long as one.

    A plan with a wide hall (`wide_hall`) passes too, but only counts when max_tries drawings give nothing better: `tries` is
    then max_tries. `tries` is None and `plan` is None when no plan passed; nothing weaker is returned silently."""
    spare = {}
    out = [{"area": a, "rooms": n, "tries": None, "plan": None} for a, n in requests]
    for t in range(0, max_tries, ahead):
        todo = [i for i, r in enumerate(out) if r["tries"] is None]
        if todo and on_try:
            on_try(t + 1)
        jobs = [(i, k) for i in todo for k in range(t + 1, min(t + ahead, max_tries) + 1)]
        for b in range(0, len(jobs), batch):
            part = jobs[b:b + batch]
            programs = [sampler.sample(*requests[i]) for i, _ in part]
            for (i, k), p, rooms in zip(part, programs, generate(model, programs, seed=seed + 1000 * t + b, device=device)):
                if out[i]["tries"] is not None:
                    continue  # an earlier one of the plans drawn together passed
                if done := finish(p, rooms, requests[i][0]):
                    if done["plan"]["wide_hall"]:
                        spare.setdefault(i, done)
                    else:
                        out[i] |= {"tries": k} | done
    for i, done in spare.items():
        if out[i]["tries"] is None:
            out[i] |= {"tries": max_tries} | done
    return out


def several(model, sampler, area: float | None, rooms, want: int = 4, max_tries: int = MAX_TRIES, seed: int = 0, device: str = "cpu",
            on_try=None, ahead: int = 8, outer: Polygon | None = None, program: dict | None = None, faults=None) -> list[dict]:
    """Up to `want` different plans for one request, in the order they were drawn. Each one passes every rule.
    Plans with a wide hall (`wide_hall`) are only returned when there is no other.

    With `faults` (a plan -> how much is wrong with it all the same, such as a bathroom without space for a shower), the best of all plans
    found come first, and up to MORE groups are drawn on top as long as fewer than `want` have no fault.

    With `outer` (the outside of a building, around (0, 0)), every plan fills it, and the area follows from it.
    With `program` (from `around`), every plan has these rooms, and the kept ones stay where they are."""
    found, wide, given, extra = [], [], {}, 0
    if outer is not None:
        inner = inside_of(outer)
        area, given = ROOMS_SHARE * inner.area, {"outline": ring(inner).tolist()}
    if program is not None:
        area = program["area_m2"]
    for t in range(0, max_tries, ahead):
        if on_try:
            on_try(t + 1, len(found))
        programs = [program or sampler.sample(area, rooms) | given for _ in range(min(ahead, max_tries - t))]
        for k, (p, drawn) in enumerate(zip(programs, generate(model, [asked(p) for p in programs], seed=seed + 1000 * t, device=device)), t + 1):
            if done := finish(p, drawn, area, outer):
                done = {"area": area, "rooms": len(p["rooms"]), "tries": k} | done
                (wide if done["plan"]["wide_hall"] else found).append(done | {"faults": faults(done) if faults else 0})
        if len(found) >= want:
            if sum(r["faults"] == 0 for r in found) >= want or extra == MORE:
                break
            extra += 1
    return sorted(found or wide, key=lambda r: r["faults"])[:want]
