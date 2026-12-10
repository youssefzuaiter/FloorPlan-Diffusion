"""Can the model produce a plan that meets the request if it gets several tries?

    python scripts/best_of_n.py --run-dir outputs/baseline
    python scripts/best_of_n.py --run-dir outputs/smoke --untrained --n 4 --candidates 2 --steps 2 --out-dir /tmp/bon

For each validation floor (its own area and room count are the request) it draws several
candidates and checks each one with the same reader and validator used everywhere else:

    area      |got - asked| / asked <= --area-tol (default 10%, the registered target)
    rooms ==  read-back room count equals the request
    rooms +-1 within one room of the request
    valid     no violation from src.utils.validator
    all       area, rooms +-1 and valid together

After every round of candidates it prints, for the first k candidates:
    per-plan   share of all candidates so far that meet each criterion (what one draw gives you)
    pass@k     share of requests where at least one of the first k candidates meets it
               (what "draw k, keep a matching one" would give; the check uses the same reader
               that scores it, so report it separately from single-sample results)

A request whose candidates never meet a criterion is one the model cannot do yet, so this
separates "needs a better sampler or selection" from "needs retraining". Validation split only.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.data.constraints import AreaBounds
from src.data.dataset import CubiCasaDataset
from src.models.generate import load_model, measure, pick_device, sample_cfg, save_grid, to_masks
from src.models.unet import FloorPlanUNet
from src.utils.validator import DesignValidator

BATCH = 8


def is_valid(mask: np.ndarray, cm_per_px: float) -> bool:
    v = DesignValidator(mask, cm_per_px)
    return not (v.check_topology() or v.check_code_compliance() or v.check_structural_feasibility())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="has model_config.json and final/model_ema.pt")
    p.add_argument("--weights", type=Path,
                   help="final/*.pt or a checkpoint-<step>/ folder (its EMA copy); default <run-dir>/final/model_ema.pt")
    p.add_argument("--untrained", action="store_true", help="random weights, only to test this script")
    p.add_argument("--n", type=int, default=16, help="validation floors")
    p.add_argument("--candidates", type=int, default=8, help="plans drawn per request")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--sampler", choices=("ddim", "ddpm"), default="ddpm")
    p.add_argument("--area-tol", type=float, default=0.10)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/diagnose"))
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)

    model_config = json.loads((args.run_dir / "model_config.json").read_text())
    device = pick_device(args.cpu)
    if args.untrained:
        model = FloorPlanUNet(tuple(model_config["block_out_channels"]),
                              model_config.get("time_conditioning", False)).eval().to(device)
    else:
        model = load_model(args.weights or args.run_dir / "final" / "model_ema.pt", model_config).to(device)
    bounds = AreaBounds(*model_config["area_bounds_m2"])
    cm, size = model_config["cm_per_px"], model_config["image_size"]

    val = CubiCasaDataset("val", augment=False, area_bounds=bounds)
    items = [val[int(i)] for i in np.linspace(0, len(val) - 1, args.n).astype(int)]
    constraints = torch.stack([it["constraints"] for it in items])
    asked_area = np.array([float(it["area_m2"]) for it in items])
    asked_rooms = np.array([int(it["room_count"]) for it in items])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    C, F = args.candidates, args.n
    area_err = np.zeros((C, F))
    got_area = np.zeros((C, F))
    got_rooms = np.zeros((C, F), int)
    valid = np.zeros((C, F), bool)
    kept = np.zeros((C, min(F, 8), 3, size, size), np.uint8)  # masks of the first 8 requests, for the grid
    print(f"{F} validation floors x {C} candidates ({args.sampler}, {args.steps} steps, guidance {args.guidance:g})")

    def criteria(k: int) -> dict[str, np.ndarray]:
        """(k, F) boolean arrays for the first k candidates."""
        a = area_err[:k] <= args.area_tol
        r0 = got_rooms[:k] == asked_rooms
        r1 = np.abs(got_rooms[:k] - asked_rooms) <= 1
        v = valid[:k]
        return {"area": a, "rooms==": r0, "rooms+-1": r1, "valid": v, "all": a & r1 & v}

    for k in range(C):
        start = time.monotonic()
        masks = np.concatenate([
            to_masks(sample_cfg(model, constraints[i:i + BATCH], args.guidance, args.steps, args.sampler,
                                seed=1000 * k + i, image_size=size, timestep_spacing="trailing"))
            for i in range(0, F, BATCH)
        ])
        for f, m in enumerate(masks):
            got_area[k, f], got_rooms[k, f] = measure(m, cm)
            valid[k, f] = is_valid(m, cm)
        area_err[k] = np.abs(got_area[k] - asked_area) / asked_area
        kept[k] = masks[:kept.shape[1]]
        crit = criteria(k + 1)
        per_plan = "  ".join(f"{n} {c.mean() * 100:4.0f}%" for n, c in crit.items())
        pass_k = "  ".join(f"{n} {c.any(axis=0).mean() * 100:4.0f}%" for n, c in crit.items())
        print(f"k={k + 1:<2} ({time.monotonic() - start:.0f} s)  per-plan: {per_plan}", flush=True)
        print(f"{'':<14}pass@{k + 1:<2}:  {pass_k}", flush=True)

    print("\nper request: candidates meeting all three criteria / area criterion alone, and the best area error")
    crit = criteria(C)
    for f in range(F):
        print(f"  asked {asked_area[f]:5.0f} m2 {asked_rooms[f]:>2} rooms | all {int(crit['all'][:, f].sum())}/{C} "
              f"| area {int(crit['area'][:, f].sum())}/{C} | rooms+-1 {int(crit['rooms+-1'][:, f].sum())}/{C} "
              f"| best area err {area_err[:, f].min() * 100:4.0f}% | got rooms {sorted(got_rooms[:, f].tolist())}")

    # Grid: for each of the first 8 requests, the candidate that is valid and closest in area.
    pick = [int(np.argmin(np.where(valid[:, f], 0, 10) + area_err[:, f] + 0.01 * np.abs(got_rooms[:, f] - asked_rooms[f])))
            for f in range(kept.shape[1])]
    captions = [f"asked {asked_area[f]:.0f} m2, {asked_rooms[f]} rooms\ngot   {got_area[pick[f], f]:.0f} m2, {got_rooms[pick[f], f]} rooms"
                for f in range(kept.shape[1])]
    path = save_grid(np.stack([kept[pick[f], f] for f in range(kept.shape[1])]), captions,
                     args.out_dir / "best_of_n.png", cols=4, scale=1)
    print(f"\nwrote {path} (best candidate per request, first {kept.shape[1]} requests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
