"""Find out why samples are speckled: model quality, EMA, or the sampler.

    python scripts/diagnose_sampling.py --run-dir outputs/baseline
    python scripts/diagnose_sampling.py --run-dir outputs/baseline --untrained   # smoke test, random weights

Three checks, each for the EMA and the raw weights in <run-dir>/final:

1. eps-MSE on real masks at fixed timesteps (train floors vs val floors, same forward
   process as training). Training loss was ~0.0005; a much higher val number means
   overfitting, a much higher EMA number means the EMA weights are broken.
2. Partial denoising: a real val mask is noised to timestep t0 and denoised back by the
   sampler with its true constraints. Speckle that already appears at t0=100 points at the
   sampler/weights; speckle that appears only at large t0 points at generation from scratch.
3. Pixel error of those reconstructions against the original mask, split into background
   (all channels empty) and the rest, plus the room count read by topology.find_rooms.

Writes <out-dir>/diagnose_<weights>.png (rows: original, then t0 = 100, 300, 600, 999).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler

from src.data.constraints import AreaBounds
from src.data.dataset import CubiCasaDataset
from src.models.generate import load_model, measure, pick_device, save_grid
from src.models.train import make_noise_scheduler
from src.models.unet import FloorPlanUNet

EPS_TIMESTEPS = (10, 50, 100, 250, 500, 750, 950)
T0S = (100, 300, 600, 999)


@torch.no_grad()
def eps_mse(model, batch, noise_scheduler, device, seed=0) -> list[float]:
    """Mean squared eps error per fixed timestep, with the same forward process as train.py."""
    x0 = batch["mask"].to(device) * 2 - 1
    constraints = batch["constraints"].to(device)
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(x0.shape, generator=g).to(device)
    out = []
    for t in EPS_TIMESTEPS:
        ts = torch.full((x0.shape[0],), t, device=device, dtype=torch.long)
        pred = model(noise_scheduler.add_noise(x0, noise, ts), ts, constraints)
        out.append(float(((pred - noise) ** 2).mean()))
    return out


@torch.no_grad()
def denoise_from(model, x0, constraints, t0, guidance, steps, noise_scheduler, seed=0) -> torch.Tensor:
    """Noise x0 (in [-1, 1]) to timestep t0, then run the DDIM sampler from there down to 0."""
    device = x0.device
    sched = DDIMScheduler.from_config(noise_scheduler.config)
    sched.set_timesteps(steps, device=device)
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(x0.shape, generator=g).to(device)
    n = x0.shape[0]
    start = sched.timesteps[sched.timesteps <= t0][0]  # largest sampler timestep not above t0
    x = noise_scheduler.add_noise(x0, noise, torch.full((n,), int(start), device=device, dtype=torch.long))
    uncond = torch.ones(n, 2, dtype=torch.bool, device=device)
    for t in sched.timesteps[sched.timesteps <= t0]:
        ts = torch.full((n,), int(t), device=device, dtype=torch.long)
        eps = model(x, ts, constraints)
        if guidance != 1.0:
            eps_u = model(x, ts, constraints, drop=uncond)
            eps = eps_u + guidance * (eps - eps_u)
        x = sched.step(eps, t, x, generator=g).prev_sample
    return x


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="has model_config.json and final/model*.pt")
    p.add_argument("--untrained", action="store_true", help="random weights, only to test this script")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--n", type=int, default=4, help="val floors to reconstruct")
    p.add_argument("--n-eps", type=int, default=32, help="floors per split for the eps-MSE table")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/diagnose"))
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)

    model_config = json.loads((args.run_dir / "model_config.json").read_text())
    device = pick_device(args.cpu)
    noise_scheduler = make_noise_scheduler()
    bounds = AreaBounds(*model_config["area_bounds_m2"])
    val = CubiCasaDataset("val", augment=False, area_bounds=bounds)
    train = CubiCasaDataset("train", augment=False, area_bounds=bounds)

    def stack(ds, n):
        idx = np.linspace(0, len(ds) - 1, n).astype(int)  # spread over the split, deterministic
        items = [ds[int(i)] for i in idx]
        return {k: torch.stack([it[k] for it in items]) for k in ("mask", "constraints")}

    eps_train, eps_val = stack(train, args.n_eps), stack(val, args.n_eps)
    recon = stack(val, args.n)

    weight_files = {"ema": args.run_dir / "final" / "model_ema.pt", "raw": args.run_dir / "final" / "model.pt"}
    if args.untrained:
        weight_files = {"untrained": None}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, path in weight_files.items():
        if path is None:
            model = FloorPlanUNet(tuple(model_config["block_out_channels"])).eval().to(device)
        else:
            model = load_model(path, model_config).to(device)
        print(f"\n=== {name} weights: {path} ===")
        print(f"eps-MSE at fixed t ({args.n_eps} floors; training loss over all t was ~0.0005)")
        print(f"{'t':>6} {'train':>10} {'val':>10}")
        tr, va = eps_mse(model, eps_train, noise_scheduler, device), eps_mse(model, eps_val, noise_scheduler, device)
        for t, a, b in zip(EPS_TIMESTEPS, tr, va):
            print(f"{t:>6} {a:>10.5f} {b:>10.5f}")

        x0 = recon["mask"].to(device) * 2 - 1
        constraints = recon["constraints"].to(device)
        real = recon["mask"].numpy().astype(np.uint8)
        background = real.sum(axis=1) == 0  # (n, H, W) pixels where no channel is set
        tiles, captions = list(real), [f"original val floor {i}" for i in range(len(real))]
        print(f"\nreconstruction from real masks (guidance {args.guidance}, {args.steps} steps)")
        print(f"{'t0':>5} {'bg err %':>9} {'fg err %':>9} {'real rooms':>11} {'got rooms':>10}")
        for t0 in T0S:
            x = denoise_from(model, x0, constraints, t0, args.guidance, args.steps, noise_scheduler)
            masks = (x > 0).to(torch.uint8).cpu().numpy()
            wrong = masks != real
            bg_err = 100 * wrong.any(axis=1)[background].mean()
            fg_err = 100 * wrong.any(axis=1)[~background].mean()
            real_rooms = [measure(m, model_config["cm_per_px"])[1] for m in real]
            got_rooms = [measure(m, model_config["cm_per_px"])[1] for m in masks]
            print(f"{t0:>5} {bg_err:>9.2f} {fg_err:>9.2f} {str(real_rooms):>11} {str(got_rooms):>10}")
            tiles += list(masks)
            captions += [f"t0={t0}: {r} rooms (real {rr})" for r, rr in zip(got_rooms, real_rooms)]
        grid = save_grid(np.stack(tiles), captions, args.out_dir / f"diagnose_{name}.png", cols=len(real), scale=1)
        print(f"wrote {grid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
