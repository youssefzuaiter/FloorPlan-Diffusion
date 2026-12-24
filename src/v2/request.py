"""Answer "area + number of rooms" with a finished plan: draw, repair, build walls and doors, check, redraw if needed."""

from __future__ import annotations

from src.v2.build import build_plan
from src.v2.draw import room_names
from src.v2.sample import RoomProgramSampler, evaluate_layout, generate

MAX_TRIES = 32


def finish(program: dict, drawn: list, area: float) -> dict | None:
    """One drawing -> a finished plan, or None when it breaks a rule."""
    layout = evaluate_layout(drawn, area, len(program["rooms"]))
    if not layout["accepted"]:
        return None
    groups = [r["group"] for r in program["rooms"]]
    plan = build_plan(layout["polygons_m"], groups, area)
    if not plan["complete"]:
        return None
    types = [program["rooms"][j].get("type", "") for j in plan["take"]]  # rooms may have swapped names
    plan["names"] = room_names(plan["groups"], plan, types)
    return {"plan": plan, "groups": plan["groups"], "asked": groups, "polygons_m": layout["polygons_m"]}


def fulfil(model, requests: list[tuple[float, int]], sampler: RoomProgramSampler, max_tries: int = MAX_TRIES,
           seed: int = 0, device: str = "cpu", batch: int = 54, on_try=None, ahead: int = 1) -> list[dict]:
    """One result per (area_m2, rooms): the first plan that passes every rule (`complete` in src/v2/build.py), and the try it
    came from. `asked` = the room groups given to the model, `groups` = what the finished rooms are. on_try(t) is called
    before try t (from 1). `ahead` plans are drawn at the same time for every request: four take about as long as one.

    `tries` is None and `plan` is None when no plan passed within max_tries; nothing weaker is returned silently."""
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
                    out[i] |= {"tries": k} | done
    return out


def several(model, sampler, area: float, rooms, want: int = 4, max_tries: int = MAX_TRIES, seed: int = 0, device: str = "cpu",
            on_try=None, ahead: int = 8) -> list[dict]:
    """Up to `want` different plans for one request, in the order they were drawn. Each one passes every rule."""
    found = []
    for t in range(0, max_tries, ahead):
        if on_try:
            on_try(t + 1, len(found))
        programs = [sampler.sample(area, rooms) for _ in range(min(ahead, max_tries - t))]
        for k, (p, drawn) in enumerate(zip(programs, generate(model, programs, seed=seed + 1000 * t, device=device)), t + 1):
            if done := finish(p, drawn, area):
                found.append({"area": area, "rooms": len(p["rooms"]), "tries": k} | done)
        if len(found) >= want:
            break
    return found[:want]
