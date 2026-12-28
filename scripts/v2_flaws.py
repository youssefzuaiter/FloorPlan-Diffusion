"""What is wrong with plans that pass every check? Two steps, so that old and new code can be compared on exactly the same drawings:

  PYTHONPATH=. python scripts/v2_flaws.py draw --ckpt step_080000.pt --out FOLDER/drawn --seed 620000 --n 60     32 drawings for each made-up wish (or --tries)
  PYTHONPATH=. python scripts/v2_flaws.py finish --drawn FOLDER/drawn --out FOLDER/new                            the valid plans among them

`finish` uses the code in PYTHONPATH: with a checkout of an older commit there, it makes the plans that commit would have made.
Then: PYTHONPATH=. python scripts/v2_flaws_report.py FOLDER/old FOLDER/new"""

import argparse
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

TRIES, AHEAD = 32, 8

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # shapely, about shapes of no size
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("draw", "finish"))
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--drawn", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--tries", type=int, default=TRIES, help="drawings for each wish")
    ap.add_argument("--garage", action="store_true", help="every home gets a garage")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.step == "draw":
        import torch

        from scripts.v2_wish_eval import wishes
        from src.v2.dataset import load_floors
        from src.v2.sample import ChosenRoomsSampler, RoomProgramSampler, generate, load_model

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        lists, model = ChosenRoomsSampler(RoomProgramSampler(load_floors(split="train"))), load_model(a.ckpt, device)
        for i, (area, wish) in enumerate(wishes(a.n, a.seed)):
            if a.garage and not wish["garage"]:
                area, wish = area + 19.0, wish | {"garage": 1}  # as large as the usual one
            if (a.out / f"{i:03d}.pickle").exists():  # drawn before a break: every request has its own seed, so nothing changes
                continue
            lists.rng = np.random.default_rng(a.seed + i)
            programs, drawn, start = [], [], time.monotonic()
            for t in range(0, a.tries, AHEAD):  # exactly as `several` in src/v2/request.py does it
                programs += (some := [lists.sample(area, wish) for _ in range(AHEAD)])
                drawn += generate(model, some, seed=a.seed + i + 1000 * t, device=device)
            (a.out / "part").write_bytes(pickle.dumps({"area": area, "wish": wish, "draw_s": time.monotonic() - start, "programs": programs, "drawn": drawn}))
            (a.out / "part").rename(a.out / f"{i:03d}.pickle")
    else:
        from src.v2.request import finish

        for f in sorted(a.drawn.glob("*.pickle")):
            d = pickle.loads(f.read_bytes())
            start = time.monotonic()
            plans = [done | {"tries": k} for k, (p, rooms) in enumerate(zip(d["programs"], d["drawn"]), 1) if (done := finish(p, rooms, d["area"]))]
            (a.out / f.name).write_bytes(pickle.dumps({k: d[k] for k in ("area", "wish", "draw_s")} | {"finish_s": time.monotonic() - start, "plans": plans}))
