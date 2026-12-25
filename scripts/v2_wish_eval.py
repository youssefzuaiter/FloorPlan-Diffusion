"""Share of made-up room wishes ("2 bedrooms, 1 bath, a garage") answered with a plan that passes every rule within k tries.

The wishes are what someone might click in the app, not the rooms of real homes; the area is the usual size of those rooms,
varied by about 12 %. Usage: PYTHONPATH=. python scripts/v2_wish_eval.py --ckpt step_080000.pt --out DIR --seed 260000
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.request import MAX_TRIES, fulfil
from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler, load_model

TYPICAL = {"living": 18.2, "kitchen": 9.7, "entry": 7.5, "bedroom": 11.3, "bath": 3.4, "closet": 2.1, "storage": 3.4, "dining": 6.3, "utility": 4.6, "garage": 19.0}


def wishes(n: int, seed: int) -> list[tuple[float, dict[str, int]]]:
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        w = {"bedroom": int(rng.choice([1, 2, 3, 4], p=[.3, .35, .25, .1])), "bath": int(rng.choice([1, 2, 3], p=[.55, .35, .1])),
             "closet": int(rng.integers(0, 4)), "storage": int(rng.integers(0, 3)), "dining": int(rng.random() < .35),
             "utility": int(rng.random() < .3), "garage": int(rng.random() < .1)}
        area = sum(TYPICAL[k] * v for k, v in w.items()) + sum(TYPICAL[k] for k in ("living", "kitchen", "entry"))
        out.append((float(round(area * np.exp(rng.normal(0, .12)))), w))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    asked = wishes(a.n, a.seed)
    lists = ChosenRoomsSampler(RoomProgramSampler(load_floors(split="train")), seed=a.seed)
    res = fulfil(load_model(a.ckpt, device), asked, lists, MAX_TRIES, a.seed, device, ahead=4)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "wishes.jsonl").open("w") as f:
        for (area, w), r in zip(asked, res):
            f.write(json.dumps({"area": area, "wish": w, "tries": r["tries"], "groups": [GROUPS[g] for g in r.get("groups", [])], "halls": r["plan"]["halls"] if r["plan"] else None, "wide_hall": bool(r["plan"] and r["plan"]["wide_hall"]),
                                "doors": [d["rooms"] for d in r["plan"]["doors"]] if r["plan"] else [], "polygons_m": r.get("polygons_m")}) + "\n")
    t = np.array([r["tries"] or 99 for r in res])
    size = np.array([sum(lists.full_wish(w).values()) + 1 for _, w in asked])
    exact = [all(Counter(GROUPS[g] for g in r["groups"])[k] == v for k, v in lists.full_wish(w).items()) for (_, w), r in zip(asked, res) if r["plan"]]
    print({f"within {k}": f"{(t <= k).sum()} of {len(t)}" for k in (1, 8, 16, 32)}, f"exactly the rooms asked for: {sum(exact)} of {len(exact)},", f"with a large hall: {sum(r['plan'] is not None and r['plan']['wide_hall'] for r in res)}")
    print({name: f"{(t[m] <= 32).sum()} of {m.sum()}" for name, m in (("up to 8 rooms", size <= 8), ("9 to 11", (size > 8) & (size < 12)), ("12 or more", size >= 12))})
