"""Does generation from pure noise fail because of how the sampler starts?

    python scripts/diagnose_sampler_variants.py --run-dir outputs/baseline
    python scripts/diagnose_sampler_variants.py --run-dir outputs/smoke --untrained --ddim-steps 4 --ddpm-steps 8

diagnose_sampling.py showed the model denoises real floors perfectly from t0 = 100..600, so the
weights and the update rule work. The cosine schedule leaves a little signal at the top
(alpha_bar is ~1e-3 at t=980, where the default DDIM spacing starts, and ~1e-8 at t=999), and the
default sampler starts at 980 from pure N(0, 1) noise. This samples the same 4 constraints
(the default 2x2 design, seed 0, guidance 1) with:

    ddim_leading    what generate.py does: 50 steps starting at t=980
    ddim_trailing   50 steps starting at t=999, ending with a jump to the clean image
    ddpm_1000       ancestral sampling over all 1000 timesteps, exactly the trained chain

and prints, per variant, how speckled the masks are: the fraction of pixels set per channel
(walls, rooms, doors/windows), the fraction of set pixels that have no set 4-neighbour (isolated
pixels; real plans are close to 0), and the area and room count that topology.find_rooms reads.
The same numbers for 4 real validation floors are the reference. Grids go to <out-dir>.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler

from src.data.constraints import AreaBounds
from src.data.dataset import CubiCasaDataset
from src.models.generate import (
    DEFAULT_AREAS_M2, DEFAULT_ROOM_COUNTS, encode_constraints, load_model, measure, pick_device, save_grid,
)
from src.models.train import make_noise_scheduler
from src.models.unet import FloorPlanUNet


@torch.no_grad()
def sample(model, constraints, noise_scheduler, steps, seed=0, image_size=256) -> np.ndarray:
    """Plain conditional sampling (guidance 1) from N(0, 1) noise; returns (n, 3, H, W) uint8 masks."""
    device = next(model.parameters()).device
    noise_scheduler.set_timesteps(steps, device=device)
    n = constraints.shape[0]
    constraints = constraints.to(device)
    g = torch.Generator().manual_seed(seed)  # same starting noise for every variant
    x = torch.randn((n, 3, image_size, image_size), generator=g).to(device) * noise_scheduler.init_noise_sigma
    for t in noise_scheduler.timesteps:
        eps = model(x, torch.full((n,), int(t), device=device, dtype=torch.long), constraints)
        x = noise_scheduler.step(eps, t, x, generator=g).prev_sample
    return (x > 0).to(torch.uint8).cpu().numpy()


def speckle(mask: np.ndarray) -> tuple[list[float], list[float]]:
    """Per channel: fraction of pixels set, and fraction of set pixels with no set 4-neighbour."""
    set_frac, isolated = [], []
    for ch in mask.astype(bool):
        neighbour = np.zeros_like(ch)
        neighbour[1:] |= ch[:-1]
        neighbour[:-1] |= ch[1:]
        neighbour[:, 1:] |= ch[:, :-1]
        neighbour[:, :-1] |= ch[:, 1:]
        set_frac.append(float(ch.mean()))
        isolated.append(float((ch & ~neighbour).sum() / max(ch.sum(), 1)))
    return set_frac, isolated


def report(name: str, masks: np.ndarray, cm_per_px: float) -> None:
    stats = [speckle(m) for m in masks]
    set_frac = np.mean([s[0] for s in stats], axis=0) * 100
    isolated = np.mean([s[1] for s in stats], axis=0) * 100
    measured = [measure(m, cm_per_px) for m in masks]
    areas = [f"{a:.0f}" for a, _ in measured]
    rooms = [c for _, c in measured]
    print(f"{name:<14} set % {set_frac[0]:5.1f} {set_frac[1]:5.1f} {set_frac[2]:5.1f} | "
          f"isolated % {isolated[0]:5.1f} {isolated[1]:5.1f} {isolated[2]:5.1f} | m2 {areas} rooms {rooms}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="has model_config.json and final/model_ema.pt")
    p.add_argument("--untrained", action="store_true", help="random weights, only to test this script")
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--ddpm-steps", type=int, default=1000)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/diagnose"))
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)

    model_config = json.loads((args.run_dir / "model_config.json").read_text())
    device = pick_device(args.cpu)
    if args.untrained:
        model = FloorPlanUNet(tuple(model_config["block_out_channels"])).eval().to(device)
    else:
        model = load_model(args.run_dir / "final" / "model_ema.pt", model_config).to(device)
    bounds = AreaBounds(*model_config["area_bounds_m2"])
    constraints = encode_constraints(DEFAULT_AREAS_M2, DEFAULT_ROOM_COUNTS, bounds)
    cfg = make_noise_scheduler().config
    cm = model_config["cm_per_px"]
    captions = [f"asked: {a:.0f} m2, {c} rooms" for a, c in zip(DEFAULT_AREAS_M2, DEFAULT_ROOM_COUNTS)]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val = CubiCasaDataset("val", augment=False, area_bounds=bounds)
    real = np.stack([val[int(i)]["mask"].numpy().astype(np.uint8) for i in np.linspace(0, len(val) - 1, 4).astype(int)])
    print("asked m2", [f"{a:.0f}" for a in DEFAULT_AREAS_M2], "rooms", list(DEFAULT_ROOM_COUNTS))
    report("real val", real, cm)

    variants = {
        "ddim_leading": (DDIMScheduler.from_config(cfg), args.ddim_steps),
        "ddim_trailing": (DDIMScheduler.from_config(cfg, timestep_spacing="trailing"), args.ddim_steps),
        "ddpm_1000": (DDPMScheduler.from_config(cfg), args.ddpm_steps),
    }
    for name, (scheduler, steps) in variants.items():
        masks = sample(model, constraints, scheduler, steps, image_size=model_config["image_size"])
        report(name, masks, cm)
        save_grid(masks, captions, args.out_dir / f"variant_{name}.png")
    print(f"grids in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
