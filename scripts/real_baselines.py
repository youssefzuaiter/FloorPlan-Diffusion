"""Reference conditions for the sampler sweep: what a generator would score if it returned real floors.

    python scripts/real_baselines.py --run-dir outputs/baseline
    python scripts/real_baselines.py --run-dir outputs/baseline --draws 5 --out /tmp/real_baselines.json

Uses the same 16 validation floors as scripts/sweep_sampler.py and scripts/best_of_n.py (each floor's own
area and room count is the request) and the same reader and validator, so the numbers sit in the same table
as the model's. No model and no GPU are needed; only the processed masks. The test split is not touched.

    real      the requested floor itself, read back: the ceiling of the reader (area err ~1%)
    random    a random real TRAINING floor, ignoring the request (--draws per request): the best a generator
              that has learned realism but ignores its constraints could score, i.e. the shuffled-constraints control
    nearest   the real TRAINING floor with the requested room count and the closest area (any room count if none
              matches, then the closest count): what copying the data gets; it follows the request by
              construction but invents nothing

Columns as in the sweep: median relative area error, room count equal / within 1, share of VALID plans,
Pearson correlation between requested and read-back area and room count.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.data.constraints import AreaBounds
from src.data.dataset import CubiCasaDataset
from src.models.generate import measure
from src.utils.validator import DesignValidator

CM_PER_PX = 10.0


def is_valid(mask: np.ndarray) -> bool:
    v = DesignValidator(mask, CM_PER_PX)
    return not (v.check_topology() or v.check_code_compliance() or v.check_structural_feasibility())


def corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def summarize(asked_area, asked_rooms, got_area, got_rooms, valid) -> dict:
    asked_area, asked_rooms = np.asarray(asked_area, float), np.asarray(asked_rooms)
    got_area, got_rooms, valid = np.asarray(got_area, float), np.asarray(got_rooms), np.asarray(valid, bool)
    err = np.abs(got_area - asked_area) / asked_area
    return {
        "n_plans": int(len(err)),
        "area_err_median_pct": round(float(np.median(err)) * 100, 1),
        "area_within_10_pct": round(float((err <= 0.10).mean()) * 100, 1),
        "rooms_equal_pct": round(float((got_rooms == asked_rooms).mean()) * 100, 1),
        "rooms_within_1_pct": round(float((np.abs(got_rooms - asked_rooms) <= 1).mean()) * 100, 1),
        "valid_pct": round(float(valid.mean()) * 100, 1),
        "corr_area": round(corr(asked_area, got_area), 2),
        "corr_rooms": round(corr(asked_rooms, got_rooms), 2),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="has model_config.json (for the area bounds)")
    p.add_argument("--n", type=int, default=16, help="validation floors (same selection as the sweep)")
    p.add_argument("--draws", type=int, default=25, help="random training floors per request")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("outputs/diagnose/real_baselines.json"))
    args = p.parse_args(argv)

    cfg = json.loads((args.run_dir / "model_config.json").read_text())
    bounds = AreaBounds(*cfg["area_bounds_m2"])
    val = CubiCasaDataset("val", augment=False, area_bounds=bounds)
    train = CubiCasaDataset("train", augment=False, area_bounds=bounds)
    idx = np.linspace(0, len(val) - 1, args.n).astype(int)
    items = [val[int(i)] for i in idx]
    asked_area = np.array([float(it["area_m2"]) for it in items])
    asked_rooms = np.array([int(it["room_count"]) for it in items])
    t_area = train.rows["area_m2"].to_numpy(float)
    t_rooms = train.rows["room_count"].to_numpy(int)

    def read(i: int):
        m = train[int(i)]["mask"].numpy().astype(np.uint8)
        a, r = measure(m, CM_PER_PX)
        return a, r, is_valid(m)

    results = {}
    # real: each request's own floor
    got = []
    for it in items:
        m = it["mask"].numpy().astype(np.uint8)
        a, r = measure(m, CM_PER_PX)
        got.append((a, r, is_valid(m)))
    results["real"] = summarize(asked_area, asked_rooms, *zip(*got))

    # random real training floors
    rng = np.random.default_rng(args.seed)
    pairs = []
    for f in range(args.n):
        for i in rng.choice(len(train), args.draws, replace=False):
            a, r, v = read(i)
            pairs.append((asked_area[f], asked_rooms[f], a, r, v))
    results["random"] = summarize(*zip(*pairs))

    # nearest real training floor: requested room count first, then the closest area
    got, picks = [], []
    for f in range(args.n):
        pool = np.flatnonzero(t_rooms == asked_rooms[f])
        if len(pool) == 0:
            gap = np.abs(t_rooms - asked_rooms[f])
            pool = np.flatnonzero(gap == gap.min())
        i = pool[np.argmin(np.abs(np.log(t_area[pool] / asked_area[f])))]
        picks.append(int(i))
        got.append(read(i))
    results["nearest"] = summarize(asked_area, asked_rooms, *zip(*got))
    results["nearest_train_rows"] = picks

    print(f"{args.n} validation floors; random = {args.draws} training floors per request")
    print(f"{'condition':<10} {'plans':>6} {'area err':>9} {'<=10%':>6} {'rooms ==':>9} {'+-1':>6} {'VALID':>6} {'corr area':>10} {'corr rooms':>11}")
    for name in ("real", "random", "nearest"):
        r = results[name]
        print(f"{name:<10} {r['n_plans']:>6} {r['area_err_median_pct']:>8.1f}% {r['area_within_10_pct']:>5.1f}% {r['rooms_equal_pct']:>8.1f}% "
              f"{r['rooms_within_1_pct']:>5.1f}% {r['valid_pct']:>5.1f}% {r['corr_area']:>10.2f} {r['corr_rooms']:>11.2f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "asked_area_m2": asked_area.round(1).tolist(),
                                    "asked_rooms": asked_rooms.tolist(), **results}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
