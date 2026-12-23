"""Answer "area + number of rooms" with a finished plan: draw, repair, build walls and doors, check, redraw if needed."""

from __future__ import annotations

from src.v2.build import build_plan
from src.v2.draw import room_names
from src.v2.sample import RoomProgramSampler, evaluate_layout, generate

MAX_TRIES = 16


def fulfil(model, requests: list[tuple[float, int]], sampler: RoomProgramSampler, max_tries: int = MAX_TRIES,
           seed: int = 0, device: str = "cpu", batch: int = 54, on_try=None) -> list[dict]:
    """One result per (area_m2, rooms): the first plan that passes every rule (`complete` in src/v2/build.py), and the try it
    came from. `asked` = the room groups given to the model, `groups` = what the finished rooms are. on_try(t) is called
    before try t (from 1).

    `tries` is None and `plan` is None when no plan passed within max_tries; nothing weaker is returned silently."""
    out = [{"area": a, "rooms": n, "tries": None, "plan": None} for a, n in requests]
    for t in range(max_tries):
        todo = [i for i, r in enumerate(out) if r["tries"] is None]
        if todo and on_try:
            on_try(t + 1)
        for b in range(0, len(todo), batch):
            ids = todo[b:b + batch]
            programs = [sampler.sample(*requests[i]) for i in ids]
            for i, p, rooms in zip(ids, programs, generate(model, programs, seed=seed + 1000 * t + b, device=device)):
                area, n = requests[i]
                layout = evaluate_layout(rooms, area, n)
                if not layout["accepted"]:
                    continue
                groups = [r["group"] for r in p["rooms"]]
                plan = build_plan(layout["polygons_m"], groups, area)
                if plan["complete"]:
                    types = [p["rooms"][j].get("type", "") for j in plan["take"]]  # rooms may have swapped names
                    plan["names"] = room_names(plan["groups"], plan, types)
                    out[i] |= {"tries": t + 1, "plan": plan, "groups": plan["groups"], "asked": groups, "polygons_m": layout["polygons_m"]}
    return out
