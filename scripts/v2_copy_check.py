"""Are finished plans copies of training homes? Similarity to the closest one: same room type in the same place, 8 symmetries.

Usage: PYTHONPATH=. python scripts/v2_copy_check.py FILE.jsonl [FILE.jsonl ...]
Each line needs "polygons_m" and "groups" (names or numbers). Homes and plans with 5 or more rooms. First row: the real validation homes.
"""

import json
import sys

import cv2
import numpy as np
import torch

from src.v2.data import GROUPS
from src.v2.dataset import load_floors, symmetry

HALF, CELL = 32, 0.4  # a square of 25.6 m in cells of 40 cm
device = "mps" if torch.backends.mps.is_available() else "cpu"


def cells(rooms: list, groups: list[int]) -> np.ndarray:
    """One layer per room type, as one long row. Drawn at 20 cm, then every second cell is used."""
    rooms = [np.array(r, float) for r in rooms]
    every = np.concatenate(rooms)
    middle, img = (every.min(0) + every.max(0)) / 2, np.zeros((4 * HALF, 4 * HALF), np.uint8)
    for r, g in zip(rooms, groups):
        cv2.fillPoly(img, [np.round(((r - middle) / (CELL / 2) + 2 * HALF) * 16).astype(np.int32)], g + 1, cv2.LINE_8, 4)
    return np.stack([img[::2, ::2] == g + 1 for g in range(len(GROUPS))]).reshape(-1)


def closest(plans: list[tuple[list, list[int]]], homes: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """For every plan, the overlap (intersection over union) with the closest home, and which home that is."""
    best, which = np.zeros(len(plans)), np.zeros(len(plans), int)
    for k in range(8):
        a = torch.from_numpy(np.stack([cells([symmetry(np.array(r, float), k) for r in rooms], groups) for rooms, groups in plans])).float().to(device)
        both = a @ homes.T
        v, w = (x.cpu().numpy() for x in (both / (a.sum(1)[:, None] + homes.sum(1) - both)).max(1))
        which, best = np.where(v > best, w, which), np.maximum(v, best)
    return best, which


def as_plan(f: dict) -> tuple[list, list[int]]:
    return [r["corners"] for r in f["rooms"]], [r["group"] for r in f["rooms"]]


if __name__ == "__main__":
    homes = torch.from_numpy(np.stack([cells(*as_plan(f)) for f in load_floors(split="train")])).float().to(device)
    sets = {"real validation homes": [as_plan(f) for f in load_floors(split="val")]}
    for name in sys.argv[1:]:
        rows = [json.loads(line) for line in open(name)]
        sets[name] = [(r["polygons_m"], [GROUPS.index(g) if isinstance(g, str) else g for g in r["groups"]]) for r in rows if r.get("polygons_m")]
    for name, plans in sets.items():
        s, _ = closest([p for p in plans if len(p[0]) >= 5], homes)
        print(f"{name[-48:]:48s} {len(s):4d} plans: median {np.median(s):.3f}, 90 % below {np.percentile(s, 90):.3f}, highest {s.max():.3f}, "
              f"0.8 or more: {(s >= .8).sum()} ({np.mean(s >= .8):.1%}), 0.9 or more: {(s >= .9).sum()} ({np.mean(s >= .9):.1%})", flush=True)
