"""v2 torch dataset: one floor = up to MAX_ROOMS rooms x MAX_CORNERS corners, as padded tensors.

Per floor:
  corners   (R*K, 2) float  corner x, y in metres / COORD_SCALE (about [-1, 1]); zeros where padded
  valid     (R*K,)   bool   real corner
  room_idx  (R*K,)   long   room slot 0..R-1
  corner_idx(R*K,)   long   corner index within its room 0..K-1
  n_corners (R*K,)   long   number of corners of that token's room
  group     (R*K,)   long   room-type group of that token's room
  room_area (R*K,)   float  log(area m²) of that token's room (target size)
  total_area ()      float  log(total area m²)
  outline   (M, 2)   float  corners of the building's inner outline (src/v2/outline.py), counter-clockwise, like corners
  outline_valid (M,) bool   real outline corner; all False = no outline given
Augmentation (train): the 8 symmetries of the square, a random order of the rooms, and if asked for, homes made up to
`stretch` longer or shorter and wider or narrower.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.v2.data import MAX_CORNERS, MAX_ROOMS, OUT
from src.v2.outline import MAX_OUTLINE, outline_of

COORD_SCALE = 12.8  # metres: the v1 canvas half-width is 12.8 m


def load_floors(path: Path = OUT / "floors.jsonl", split: str | None = None) -> list[dict]:
    with Path(path).open() as f:
        floors = [json.loads(line) for line in f]
    return [fl for fl in floors if split is None or fl["split"] == split]


def symmetry(pts: np.ndarray, k: int) -> np.ndarray:
    """One of the 8 symmetries of the square (k in 0..7) applied to (N, 2) points."""
    out = pts.copy()
    for _ in range(k % 4):
        out = np.stack([-out[:, 1], out[:, 0]], axis=1)
    if k >= 4:
        out[:, 0] = -out[:, 0]
    return out


def encode(floor: dict, sym: int = 0, order: list[int] | None = None) -> dict[str, torch.Tensor]:
    R, K = MAX_ROOMS, MAX_CORNERS
    rooms = floor["rooms"]
    order = order if order is not None else list(range(len(rooms)))
    corners = np.zeros((R * K, 2), np.float32)
    valid = np.zeros(R * K, bool)
    room_idx = np.repeat(np.arange(R), K)
    corner_idx = np.tile(np.arange(K), R)
    n_corners = np.zeros(R * K, np.int64)
    group = np.zeros(R * K, np.int64)
    room_area = np.zeros(R * K, np.float32)
    for slot, i in enumerate(order):
        room = rooms[i]
        pts = symmetry(np.asarray(room["corners"], np.float64), sym)
        if sym >= 4:  # a mirror reverses the winding; keep counter-clockwise
            pts = pts[::-1]
        n = len(pts)
        s = slice(slot * K, slot * K + n)
        corners[s] = pts / COORD_SCALE
        valid[s] = True
        n_corners[slot * K:(slot + 1) * K] = n
        group[slot * K:(slot + 1) * K] = room["group"]
        room_area[slot * K:(slot + 1) * K] = math.log(room["area_m2"])
    outline, outline_valid = np.zeros((MAX_OUTLINE, 2), np.float32), np.zeros(MAX_OUTLINE, bool)
    if floor.get("outline"):
        pts = symmetry(np.asarray(floor["outline"], np.float64), sym)
        pts = pts[::-1] if sym >= 4 else pts
        outline[:len(pts)], outline_valid[:len(pts)] = pts / COORD_SCALE, True
    return {
        "outline": torch.from_numpy(outline), "outline_valid": torch.from_numpy(outline_valid),
        "corners": torch.from_numpy(corners), "valid": torch.from_numpy(valid),
        "room_idx": torch.from_numpy(room_idx), "corner_idx": torch.from_numpy(corner_idx),
        "n_corners": torch.from_numpy(n_corners), "group": torch.from_numpy(group),
        "room_area": torch.from_numpy(room_area),
        "total_area": torch.tensor(math.log(floor["area_m2"]), dtype=torch.float32),
    }


def stretched(floor: dict, by: np.ndarray) -> dict:
    """The home with x and y multiplied by the two numbers in `by`: walls stay straight, rooms stay next to each other."""
    by = by * min(1.0, COORD_SCALE / max(np.abs(np.asarray(r["corners"]) * by).max() for r in floor["rooms"]))  # never beyond the canvas
    size, grow = float(by[0] * by[1]), lambda c: (np.asarray(c, float) * by).tolist()
    rooms = [r | {"corners": grow(r["corners"]), "area_m2": r["area_m2"] * size} for r in floor["rooms"]]
    return floor | {"rooms": rooms, "area_m2": floor["area_m2"] * size} | ({"outline": grow(floor["outline"])} if floor.get("outline") else {})


class FloorDataset(Dataset):
    def __init__(self, split: str, path: Path = OUT / "floors.jsonl", augment: bool = False, seed: int = 0, outlines: bool = False, stretch: float = 0.0):
        self.floors = load_floors(path, split)
        if outlines:
            self.floors = [fl | {"outline": outline_of([r["corners"] for r in fl["rooms"]])} for fl in self.floors]
        self.augment, self.stretch = augment, stretch
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.floors)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        fl = self.floors[i]
        if self.augment:
            if self.stretch:
                fl = stretched(fl, np.exp(self.rng.uniform(-self.stretch, self.stretch, 2)))
            sym = int(self.rng.integers(8))
            order = list(self.rng.permutation(len(fl["rooms"])))
            return encode(fl, sym, order)
        return encode(fl)
