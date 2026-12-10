"""Pick sampler settings (steps, guidance) on the validation split, with the fixed DDIM start.

    python scripts/sweep_sampler.py --run-dir outputs/baseline
    python scripts/sweep_sampler.py --run-dir outputs/smoke --untrained --n 2 --configs ddpm:3:1 --out-dir /tmp/sweep

Each validation floor's own (area, room count) is the request, so the reader's error on the
real floor is the floor of what any sample can score. Per config ([sampler:]steps:guidance) it prints:

    area err     median |got - asked| / asked, in % (registered target <= 10)
    rooms ==/+-1 share of samples whose read-back room count equals / is within 1 of the request
                 (registered targets >= 40 / >= 80)
    collapsed    samples whose read-back area is under 20% of the request
    isolated %   set pixels with no set 4-neighbour, per channel (walls, rooms, doors/windows);
                 real plans are ~0
    VALID %      share of samples with no violation from src.utils.validator (connectivity,
                 one room >= 8 m2, span <= 10 m)

Only the validation split is used, so the test split stays untouched for the final evaluation.
Writes <out-dir>/sweep_<sampler>_s<steps>_g<guidance>.png (first 8 samples) for each config.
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
from src.utils.validator import DesignValidator
from scripts.diagnose_sampler_variants import speckle

BATCH = 8


def valid_share(masks: np.ndarray, cm_per_px: float) -> float:
    """Share of masks with no violation from the three validator checks (the app's VALID verdict)."""
    def is_valid(mask: np.ndarray) -> bool:
        v = DesignValidator(mask, cm_per_px)
        return not (v.check_topology() or v.check_code_compliance() or v.check_structural_feasibility())

    return float(np.mean([is_valid(m) for m in masks]))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation, nan when either side is constant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="has model_config.json and final/model_ema.pt")
    p.add_argument("--untrained", action="store_true", help="random weights, only to test this script")
    p.add_argument("--n", type=int, default=16, help="validation floors")
    p.add_argument("--configs", nargs="+", default=["ddim:50:1", "ddim:50:2", "ddim:250:1", "ddpm:250:1"],
                   help="[sampler:]steps:guidance, sampler is ddim (default) or ddpm; guidance 1 runs the model once per step")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/diagnose"))
    p.add_argument("--per-sample", action="store_true", help="also list asked -> got area and room count for every plan")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)

    model_config = json.loads((args.run_dir / "model_config.json").read_text())
    device = pick_device(args.cpu)
    if args.untrained:
        from src.models.unet import FloorPlanUNet
        model = FloorPlanUNet(tuple(model_config["block_out_channels"])).eval().to(device)
    else:
        model = load_model(args.run_dir / "final" / "model_ema.pt", model_config).to(device)
    bounds = AreaBounds(*model_config["area_bounds_m2"])
    cm, size = model_config["cm_per_px"], model_config["image_size"]

    val = CubiCasaDataset("val", augment=False, area_bounds=bounds)
    items = [val[int(i)] for i in np.linspace(0, len(val) - 1, args.n).astype(int)]
    constraints = torch.stack([it["constraints"] for it in items])
    asked_area = np.array([float(it["area_m2"]) for it in items])
    asked_rooms = np.array([int(it["room_count"]) for it in items])
    real = np.stack([it["mask"].numpy().astype(np.uint8) for it in items])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def row(name: str, masks: np.ndarray) -> None:
        got = [measure(m, cm) for m in masks]
        area, rooms = np.array([g[0] for g in got]), np.array([g[1] for g in got])
        err = np.abs(area - asked_area) / asked_area * 100
        iso = np.mean([speckle(m)[1] for m in masks], axis=0) * 100
        print(f"{name:<10} area err {np.median(err):6.1f}% | rooms == {np.mean(rooms == asked_rooms) * 100:5.1f}% "
              f"+-1 {np.mean(np.abs(rooms - asked_rooms) <= 1) * 100:5.1f}% | collapsed {int((area < 0.2 * asked_area).sum()):>2}/{len(masks)} | "
              f"isolated % {iso[0]:4.1f} {iso[1]:4.1f} {iso[2]:4.1f} | VALID {valid_share(masks, cm) * 100:5.1f}%")
        # Correlation between asked and got: ~0 means the constraint is ignored, high with a bias means miscalibrated.
        print(f"{'':<10} corr(asked, got): area {corr(asked_area, area):5.2f}  rooms {corr(asked_rooms, rooms):5.2f}")
        if args.per_sample:
            print(f"{'':<10} area asked->got  {' '.join(f'{a:.0f}>{g:.0f}' for a, g in zip(asked_area, area))}")
            print(f"{'':<10} rooms asked->got {' '.join(f'{a}>{g}' for a, g in zip(asked_rooms, rooms))}")

    print(f"{args.n} validation floors; requests are each floor's own area and room count")
    row("real", real)
    for cfg in args.configs:
        parts = cfg.split(":")
        sampler = parts.pop(0) if len(parts) == 3 else "ddim"
        steps, guidance = int(parts[0]), float(parts[1])
        start = time.monotonic()
        masks = np.concatenate([
            to_masks(sample_cfg(model, constraints[i:i + BATCH], guidance, steps, sampler, seed=i, image_size=size,
                                timestep_spacing="trailing"))
            for i in range(0, len(constraints), BATCH)
        ])
        elapsed = time.monotonic() - start
        name = f"{sampler}:{steps}:{guidance:g}"
        row(name, masks)
        print(f"{'':<12} sampled {len(masks)} plans in {elapsed:.0f} s ({elapsed / len(masks):.1f} s per plan on {device})", flush=True)
        captions = [f"asked {a:.0f} m2, {r} rooms" for a, r in zip(asked_area[:8], asked_rooms[:8])]
        save_grid(masks[:8], captions, args.out_dir / f"sweep_{sampler}_s{steps}_g{guidance:g}.png", cols=4, scale=1)
    print(f"grids in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
