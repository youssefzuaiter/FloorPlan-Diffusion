"""Can the model fill a given building outline? Validation homes: outline and number of rooms from the home, plan from the model.

Every home gets --tries drawings. The room list comes from training homes of a similar size, as in the app.
Usage: PYTHONPATH=. python scripts/v2_outline_eval.py --ckpt step.pt --out FILE.jsonl --seed 1 --tries 8 [--homes 64] [--no_outline] [--choose]
--no_outline hides the outline from the model (to see what the outline adds); the plan still has to fit it.
--choose asks for the rooms of the home (2 bedrooms, 1 bathroom, ...), within what the app offers, instead of their number.
A plan with a wide hall is kept in reserve, as in the app: it counts, at the last try, when nothing better was drawn.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Polygon

from src.v2.build import WALL_OUT, frame_of
from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.outline import outline_of, ring
from src.v2.request import ROOMS_SHARE, finish, inside_of, off_outline
from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler, generate, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--tries", type=int, default=32)
ap.add_argument("--homes", type=int, default=0, help="only this many homes, spread over the list")
ap.add_argument("--no_outline", action="store_true")
ap.add_argument("--choose", action="store_true")
a = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model, sampler = load_model(a.ckpt, device), RoomProgramSampler(load_floors(split="train"), seed=a.seed)
lists = ChosenRoomsSampler(sampler, seed=a.seed) if a.choose else sampler


def wish(home: dict) -> dict[str, int]:
    """The rooms someone would click to get this home."""
    have = Counter(GROUPS[r["group"]] for r in home["rooms"])
    return {k: min(max(have[k], low), high) for k, (low, high) in ChosenRoomsSampler.CHOICES.items()}


homes = []
for k, f in enumerate(load_floors(split="val")):
    o = outline_of([r["corners"] for r in f["rooms"]])
    outer = Polygon(o).buffer(WALL_OUT, join_style="mitre") if o else None
    if outer is not None and len(f["rooms"]) <= 18 and frame_of(outer) is not None:
        ask = len(f["rooms"])
        if a.choose:
            try:
                ask = wish(f)
                lists.full_wish(ask)
            except ValueError:  # too few rooms to choose them in the app
                continue
        homes.append({"k": k, "n": len(f["rooms"]), "ask": ask, "outer": outer, "area": ROOMS_SHARE * inside_of(outer).area, "tries": None, "off": []})
if a.homes:
    homes = [homes[i] for i in np.linspace(0, len(homes) - 1, a.homes).round().astype(int)]
spare = {}
for t in range(1, a.tries + 1):
    todo = [h for h in homes if h["tries"] is None]
    for b in range(0, len(todo), 48):
        part = todo[b:b + 48]
        programs = [lists.sample(h["area"], h["ask"]) | ({} if a.no_outline else {"outline": ring(inside_of(h["outer"])).tolist()}) for h in part]
        for h, p, drawn in zip(part, programs, generate(model, programs, seed=a.seed + 1000 * t + b, device=device)):
            h["off"].append(round(off_outline(drawn, h["outer"]), 4) if all(Polygon(r).is_valid for r in drawn) else None)
            if done := finish(p, drawn, h["area"], h["outer"]):
                plan = done["plan"]
                made = {"tries": t, "polygons_m": done["polygons_m"], "groups": done["groups"], "names": plan["names"], "halls": plan["halls"], "wide_hall": plan["wide_hall"],
                        "doors": [d["rooms"] for d in plan["doors"]], "off_plan": round(plan["outer"].symmetric_difference(h["outer"]).area, 4)}
                if plan["wide_hall"]:
                    spare.setdefault(h["k"], made | {"tries": a.tries})
                else:
                    h |= made
for h in homes:
    if h["tries"] is None:
        h |= spare.get(h["k"], {})
a.out.parent.mkdir(parents=True, exist_ok=True)
with a.out.open("w") as f:
    for h in homes:
        f.write(json.dumps(h | {"outer": np.round(ring(h["outer"]), 3).tolist()}) + "\n")

first = [h["off"][0] for h in homes if h["off"][0] is not None]
print(f"{len(homes)} homes. First drawing, share of the outline missed: median {np.median(first):.3f}, within 10 %: {np.mean(np.array(first) <= 0.1):.1%}")
for k in (1, 2, 4, 8, 16, 32):
    if k <= a.tries:
        print(f"  finished plan within {k:2d} tries: {np.mean([h['tries'] is not None and h['tries'] <= k for h in homes]):.1%}")
for lo, hi in ((1, 5), (6, 8), (9, 11), (12, 18)):
    if g := [h for h in homes if lo <= h["n"] <= hi]:
        print(f"  {lo}-{hi} rooms: {sum(h['tries'] is not None for h in g)} of {len(g)}")
got = [h for h in homes if h["tries"] is not None]
print(f"  halls: median {np.median([h['halls'] for h in got if h['n'] >= 5]):.1%} of the home, plans from the reserve: {sum(h['wide_hall'] for h in got)} of {len(got)}")
print(f"  largest difference between a finished building and its outline: {max(h['off_plan'] for h in got):.4f} m2")
print("  outline corners of the homes without a plan:", dict(sorted(Counter(len(h["outer"].exterior.coords) - 1 for h in homes if h["tries"] is None).items())))
