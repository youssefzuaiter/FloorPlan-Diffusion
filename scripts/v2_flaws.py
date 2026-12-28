"""What is wrong with plans that pass every check? Every valid plan of 32 drawings for made-up wishes, furnished, with its flaws.

Usage: PYTHONPATH=. python scripts/v2_flaws.py --ckpt step_080000.pt --out FILE.jsonl --seed 610000 --n 60
With all 32 drawings on file, any way of choosing the four plans to show can be compared afterwards (scripts/v2_flaws_report.py)."""

import argparse
import json
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Polygon

from scripts.v2_wish_eval import wishes
from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.draw import _swings, room_names
from src.v2.furnish import furnish
from src.v2.request import MAX_TRIES, several
from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler, load_model


def middle(hinge, shut, wide) -> np.ndarray:
    """The point halfway through a door's swing."""
    way = (np.asarray(shut) + np.asarray(wide)) / 2 - np.asarray(hinge)
    return np.asarray(hinge) + way / np.linalg.norm(way) * np.linalg.norm(np.asarray(shut) - np.asarray(hinge))


def flaws(r: dict) -> dict:
    plan, kinds = r["plan"], [GROUPS[g] for g in r["groups"]]
    names = plan.get("names") or room_names(r["groups"], plan)
    start = time.monotonic()
    f = furnish(plan, r["groups"])
    seconds = time.monotonic() - start
    size = {i: room.area for i, room in enumerate(plan["rooms"])}
    living = max((size[i] for i, k in enumerate(kinds) if k == "living"), default=0)
    lit = {w["room"] for w in plan["windows"]}
    leaves = [Polygon([hinge, shut, middle(hinge, shut, wide), wide]) for _, hinge, shut, wide in _swings(plan)]
    return {"tries": r["tries"], "wide_hall": bool(plan["wide_hall"]), "halls": round(plan["halls"], 3), "furnish_s": round(seconds, 2),
            "rooms": [[names[i], kinds[i], round(size[i], 1)] for i in range(len(kinds))],
            "missing": [[names[i], kinds[i], round(size[i], 1), what] for i, gone in f["missing"].items() for what in gone],
            "garage_without_car": sum(k == "garage" and not any(it.kind == "car" and it.room == i for it in f["items"]) for i, k in enumerate(kinds)),
            "bedroom_larger_than_living": any(k == "bedroom" and size[i] > living for i, k in enumerate(kinds)),
            "doors_that_hit": sum(a.intersection(b).area > 0.05 for a, b in combinations(leaves, 2)),
            "kitchen_without_window": any(k == "kitchen" and i not in lit for i, k in enumerate(kinds)),
            "corners": len(plan["outer"].exterior.coords) - 1}


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # shapely, about shapes of no size
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    lists, model = ChosenRoomsSampler(RoomProgramSampler(load_floors(split="train"))), load_model(a.ckpt, device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for i, (area, wish) in enumerate(wishes(a.n, a.seed)):
            lists.rng = np.random.default_rng(a.seed + i)
            start = time.monotonic()
            found = several(model, lists, area, wish, want=MAX_TRIES + 1, seed=a.seed + i, device=device)
            drawn = time.monotonic() - start
            f.write(json.dumps({"i": i, "area": area, "wish": wish, "draw_s": round(drawn, 1), "plans": [flaws(r) for r in found]}) + "\n")
            f.flush()
