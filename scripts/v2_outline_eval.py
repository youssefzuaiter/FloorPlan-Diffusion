"""Can the model fill a given building outline? Validation homes: outline and number of rooms from the home, plan from the model.

Every home gets --tries drawings. The room list comes from training homes of a similar size, as in the app.
Usage: PYTHONPATH=. python scripts/v2_outline_eval.py --ckpt step.pt --out FILE.jsonl --seed 1 --tries 8 [--homes 64] [--no_outline]
--no_outline hides the outline from the model (to see what the outline adds); the plan still has to fit it.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Polygon

from src.v2.build import WALL_OUT, frame_of
from src.v2.dataset import load_floors
from src.v2.outline import outline_of, ring
from src.v2.request import ROOMS_SHARE, finish, inside_of, off_outline
from src.v2.sample import RoomProgramSampler, generate, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--tries", type=int, default=32)
ap.add_argument("--homes", type=int, default=0, help="only this many homes, spread over the list")
ap.add_argument("--no_outline", action="store_true")
a = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

homes = []
for k, f in enumerate(load_floors(split="val")):
    o = outline_of([r["corners"] for r in f["rooms"]])
    outer = Polygon(o).buffer(WALL_OUT, join_style="mitre") if o else None
    if outer is not None and len(f["rooms"]) <= 18 and frame_of(outer) is not None:
        homes.append({"k": k, "n": len(f["rooms"]), "outer": outer, "area": ROOMS_SHARE * inside_of(outer).area, "tries": None, "off": []})
if a.homes:
    homes = [homes[i] for i in np.linspace(0, len(homes) - 1, a.homes).round().astype(int)]
model, sampler = load_model(a.ckpt, device), RoomProgramSampler(load_floors(split="train"), seed=a.seed)
for t in range(1, a.tries + 1):
    todo = [h for h in homes if h["tries"] is None]
    for b in range(0, len(todo), 48):
        part = todo[b:b + 48]
        programs = [sampler.sample(h["area"], h["n"]) | ({} if a.no_outline else {"outline": ring(inside_of(h["outer"])).tolist()}) for h in part]
        for h, p, drawn in zip(part, programs, generate(model, programs, seed=a.seed + 1000 * t + b, device=device)):
            h["off"].append(round(off_outline(drawn, h["outer"]), 4) if all(Polygon(r).is_valid for r in drawn) else None)
            if done := finish(p, drawn, h["area"], h["outer"]):
                h |= {"tries": t, "polygons_m": done["polygons_m"], "groups": done["groups"], "names": done["plan"]["names"]}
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
print("  outline corners of the homes without a plan:", dict(sorted(Counter(len(h["outer"].exterior.coords) - 1 for h in homes if h["tries"] is None).items())))
