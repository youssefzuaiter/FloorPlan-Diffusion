"""Can the model redraw a finished plan around the rooms someone likes?

First the plans and the rooms to keep, made with the normal weights (once, then every model gets the same ones):
  PYTHONPATH=. python scripts/v2_keep_eval.py --make homes.jsonl --ckpt step_080000.pt --seed 1 --n 200
Then the redrawing. A drawing counts when it passes every rule of the app and the kept rooms are still the same:
  PYTHONPATH=. python scripts/v2_keep_eval.py --homes homes.jsonl --ckpt keep.pt --seed 2 --tries 32 --out result.jsonl

The wishes are those of scripts/v2_wish_eval.py; with --make --outlines (and the weights for outlines), every plan fills the
outline of a validation home instead. In every home, 1 to half of its rooms are kept, chosen at random, and the outside of the building.
--all goes on after the first plan (share of all drawings). --need 0.1 ends with an error when fewer drawings pass.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Polygon

from scripts.v2_wish_eval import wishes
from src.v2.build import WALL_OUT, frame_of
from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.outline import outline_of, ring
from src.v2.request import MAX_TRIES, around, asked, finish, fulfil, several
from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler, generate, load_model


def picks(seed: int, i: int, n: int) -> list[int]:
    """The rooms to keep: 1 to half of them."""
    g = np.random.default_rng([seed, i])
    return sorted(g.permutation(n)[: int(g.integers(1, max(2, n // 2) + 1))].tolist())


def home_of(done: dict, keep: list[int]) -> dict:
    before = around(done, list(range(len(done["groups"]))))[0]["rooms"]
    program, outer = around(done, keep)
    return {"keep": keep, "program": program, "before": [np.round(r["corners"], 3).tolist() for r in before], "outer": None if outer is None else ring(outer).tolist()}


def fill_outlines(model, n: int, seed: int, device: str) -> list[dict | None]:
    """The first plan that the app would give for the outlines of n validation homes, with the rooms of those homes."""
    lists, todo = ChosenRoomsSampler(RoomProgramSampler(load_floors(split="train")), seed=seed), []
    for f in load_floors(split="val"):
        o = outline_of([r["corners"] for r in f["rooms"]])
        outer = Polygon(o).buffer(WALL_OUT, join_style="mitre") if o else None
        if outer is None or len(f["rooms"]) > 18 or frame_of(outer) is None:
            continue
        have = Counter(GROUPS[r["group"]] for r in f["rooms"])
        ask = {k: min(max(have[k], low), high) for k, (low, high) in ChosenRoomsSampler.CHOICES.items()}
        try:
            lists.full_wish(ask)
        except ValueError:  # too few rooms to choose them in the app
            continue
        todo.append((outer, ask))
    todo = [todo[i] for i in np.linspace(0, len(todo) - 1, n).round().astype(int)]
    found = [several(model, lists, None, ask, want=1, seed=seed + 100000 * i, device=device, outer=outer) for i, (outer, ask) in enumerate(todo)]
    return [f[0] | {"outer": outer} if f else None for f, (outer, _) in zip(found, todo)]


def overlap(a, b) -> float:
    a, b = Polygon(a).buffer(0), Polygon(b).buffer(0)
    return a.intersection(b).area / a.union(b).area


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--make", type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--outlines", action="store_true")
    ap.add_argument("--homes", type=Path)
    ap.add_argument("--first", type=int, default=0, help="only the first homes of the file")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tries", type=int, default=MAX_TRIES)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--need", type=float)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_model(a.ckpt, device)

    if a.make:
        if a.outlines:
            done = fill_outlines(model, a.n, a.seed, device)
        else:
            lists = ChosenRoomsSampler(RoomProgramSampler(load_floors(split="train")), seed=a.seed)
            done = fulfil(model, wishes(a.n, a.seed), lists, MAX_TRIES, a.seed, device, ahead=4)
        homes = [home_of(d, picks(a.seed, i, len(d["groups"]))) for i, d in enumerate(done) if d and d["plan"]]
        a.make.parent.mkdir(parents=True, exist_ok=True)
        a.make.write_text("".join(json.dumps(h) + "\n" for h in homes))
        print(f"{len(homes)} homes of {a.n} requests, rooms kept:", dict(sorted(Counter(len(h["keep"]) for h in homes).items())))
        raise SystemExit

    homes = [json.loads(line) for line in a.homes.open()][: a.first or None]
    for h in homes:
        h |= {"tries": None, "passed": 0, "drawn": 0, "same": None}
    for t in range(1, a.tries + 1):
        todo = [h for h in homes if a.all or h["tries"] is None]
        for b in range(0, len(todo), 48):
            part = todo[b:b + 48]
            for h, drawn in zip(part, generate(model, [asked(h["program"]) for h in part], seed=a.seed + 1000 * t + b, device=device)):
                h["drawn"] += 1
                if done := finish(h["program"], drawn, h["program"]["area_m2"], Polygon(h["outer"]) if h["outer"] else None):
                    h["passed"] += 1
                    if h["tries"] is None:
                        now = done["plan"]["rooms"]
                        h["same"] = float(np.mean([overlap(now[i].exterior.coords, r) for i, r in enumerate(h["before"]) if i not in h["keep"]]))
                        h |= {"tries": t, "groups": done["groups"], "rooms": [np.round(r.exterior.coords, 3).tolist() for r in now], "wide_hall": done["plan"]["wide_hall"]}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps({k: v for k, v in h.items() if k != "program"}) + "\n" for h in homes))
    share = sum(h["passed"] for h in homes) / sum(h["drawn"] for h in homes)
    print(f"{len(homes)} homes, {sum(h['passed'] for h in homes)} of {sum(h['drawn'] for h in homes)} drawings pass every rule with the kept rooms unchanged ({share:.1%})")
    for k in (1, 2, 4, 8, 16, 32):
        if k <= a.tries:
            print(f"  a plan within {k:2d} tries: {np.mean([h['tries'] is not None and h['tries'] <= k for h in homes]):.1%}")
    for name, few in (("1 room kept", lambda k: k == 1), ("2 or 3", lambda k: 2 <= k <= 3), ("4 or more", lambda k: k > 3)):
        if g := [h for h in homes if few(len(h["keep"]))]:
            print(f"  {name}: {sum(h['tries'] is not None for h in g)} of {len(g)} homes")
    if same := [h["same"] for h in homes if h["same"] is not None]:
        print(f"  how much the other rooms still cover their old place: median {np.median(same):.2f} (1 = nothing changed)")
        print(f"  plans with a large hall: {sum(h.get('wide_hall', False) for h in homes)}")
    if a.need is not None and share < a.need:
        raise SystemExit(f"STOP: only {share:.1%} of the drawings can be used (needed {a.need:.0%})")
