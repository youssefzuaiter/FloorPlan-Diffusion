"""Share of validation requests answered with a plan that passes every rule within k tries.

Usage: PYTHONPATH=. python scripts/v2_retry_eval.py --ckpt step_080000.pt --out DIR --seed 60000 --tries 16 [--part 0/2]
"""

import argparse
import json
from pathlib import Path

import torch

from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.request import fulfil
from src.v2.sample import RoomProgramSampler, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--tries", type=int, default=16)
ap.add_argument("--part", default="0/1")
ap.add_argument("--split", choices=("val", "test"), default="val")
a = ap.parse_args()
part, of = map(int, a.part.split("/"))
device = "mps" if torch.backends.mps.is_available() else "cpu"
val = load_floors(split=a.split)
ids = list(range(len(val)))[part::of]
seed = a.seed + 100_000 * part
res = fulfil(load_model(a.ckpt, device), [(val[i]["area_m2"], len(val[i]["rooms"])) for i in ids],
             RoomProgramSampler(load_floors(split="train"), seed=seed), a.tries, seed, device)
a.out.mkdir(parents=True, exist_ok=True)
with (a.out / f"requests_part{part}.jsonl").open("w") as f:
    for i, r in zip(ids, res):
        f.write(json.dumps({"k": i, "target_area": r["area"], "n_target": r["rooms"], "tries": r["tries"],
                            "area_m2": r["plan"]["area_m2"] if r["plan"] else None,
                            "halls": r["plan"]["halls"] if r["plan"] else None, "wide_hall": bool(r["plan"] and r["plan"]["wide_hall"]),
                            "doors": [d["rooms"] for d in r["plan"]["doors"]] if r["plan"] else [], "polygons_m": r.get("polygons_m"), "asked": [GROUPS[g] for g in r.get("asked", [])],
                            "groups": [GROUPS[g] for g in r.get("groups", [])], "names": r["plan"]["names"] if r["plan"] else []}) + "\n")
