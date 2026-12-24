"""Does the model use the outline? Error of the predicted room corners on validation homes, given each home's own outline,
no outline, and another home's outline. If the model uses it, a wrong outline makes the prediction worse.

Usage: PYTHONPATH=. python scripts/v2_outline_check.py --ckpt step.pt [--rooms 7] [--need 0.10]
With --need, the program ends with an error when a wrong outline costs less than this many metres on average.
"""

import argparse
from pathlib import Path

import torch

from src.v2.dataset import COORD_SCALE, FloorDataset
from src.v2.sample import load_model
from src.v2.train import make_scheduler

LEVELS = (900, 800, 650, 500, 350, 200)  # noise levels, from almost only noise to almost clean

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--rooms", type=int, default=18, help="homes with up to this many rooms")
ap.add_argument("--homes", type=int, default=256)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--need", type=float)
a = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
data = FloorDataset("val", outlines=True)
data.floors = [f for f in data.floors if f["outline"] and len(f["rooms"]) <= a.rooms][: a.homes]
batches = [{k: torch.stack([x[k] for x in part]) for k in part[0]} for part in
           ([data[i] for i in range(s, min(s + a.batch, len(data)))] for s in range(0, len(data), a.batch))]
model, sched = load_model(a.ckpt, device), make_scheduler()


@torch.no_grad()
def errors(outline: str) -> list[float]:
    out = []
    for t in LEVELS:
        g, total, corners, share = torch.Generator().manual_seed(t), 0.0, 0, sched.alphas_cumprod[t]
        for b in batches:
            b, x0 = dict(b), b["corners"]
            noise, tt = torch.randn(x0.shape, generator=g), torch.full((len(x0),), t)
            if outline == "none":
                b["outline_valid"] = torch.zeros_like(b["outline_valid"])
            elif outline == "another home's":
                b["outline"], b["outline_valid"] = b["outline"].roll(1, 0), b["outline_valid"].roll(1, 0)
            x = sched.add_noise(x0, noise, tt) * b["valid"][..., None]
            pred = model(x.to(device), tt.to(device), {k: v.to(device) for k, v in b.items()}).float().cpu()
            total += float((((pred - noise) ** 2).sum(-1) * b["valid"]).sum() * (1 - share) / share)
            corners += int(b["valid"].sum())
        out.append((total / corners) ** 0.5 * COORD_SCALE)
    return out


print(f"{a.ckpt.name}, {len(data)} validation homes: error of the predicted corners in metres")
print("noise level".ljust(18), *(f"{t:6d}" for t in LEVELS))
rows = {k: errors(k) for k in ("own", "none", "another home's")}
for k, r in rows.items():
    print(k.ljust(18), *(f"{v:6.2f}" for v in r))
cost = sum(w - o for w, o in zip(rows["another home's"], rows["own"])) / len(LEVELS)
print(f"a wrong outline costs {cost:.2f} m on average")
if a.need is not None and cost < a.need:
    raise SystemExit(f"STOP: the model does not use the outline yet (needed {a.need:.2f} m)")
