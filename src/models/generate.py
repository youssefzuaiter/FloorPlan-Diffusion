"""Sample floor plans with classifier-free guidance (CFG) and save a 2x2 grid.

    python -m src.models.generate                                    # EMA weights of outputs/baseline
    python -m src.models.generate --area-m2 45 45 110 110 --room-count 4 9 4 9 --guidance-scale 7.5
    python -m src.models.generate --weights outputs/baseline/checkpoint-12000 --out outputs/samples/step12000.png

At every timestep the U-Net runs twice on the same x_t: once with the constraint tokens
(cond) and once with the learned null tokens (uncond), the input it saw in the 10% of
training steps whose constraints were dropped. The two noise predictions are blended:

    eps = uncond + guidance_scale * (cond - uncond)

guidance_scale 0 is unconditional sampling, 1 is plain conditional sampling, and larger
values push samples further toward the constraints (default 7.5).

The grid draws walls dark grey, rooms light green and doors/windows orange. Each tile is
captioned with the requested constraints and the ones measured on the generated mask.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.training_utils import EMAModel
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file

from src.data.constraints import AreaBounds, normalize_area
from src.data.download_cubicasa import PROJECT_ROOT
from src.data.svg_parser import OPENING, ROOM, WALL, save_mask
from src.models.train import make_noise_scheduler
from src.models.unet import FloorPlanUNet
from src.utils.topology import find_rooms

DEFAULT_RUN = PROJECT_ROOT / "outputs" / "baseline"
# 2x2 design: rows vary area, columns vary room count, so each constraint's effect is visible.
DEFAULT_AREAS_M2 = (50.0, 50.0, 110.0, 110.0)
DEFAULT_ROOM_COUNTS = (5, 10, 5, 10)

BACKGROUND, ROOM_RGB, WALL_RGB, OPENING_RGB = (255, 255, 255), (190, 228, 180), (60, 60, 60), (240, 140, 40)


def pick_device(cpu: bool = False) -> torch.device:
    if cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(weights: Path, model_config: dict, ema: bool = True) -> FloorPlanUNet:
    """Load weights from final/model*.pt, or from a checkpoint-<step>/ folder (its EMA copy unless ema=False)."""
    model = FloorPlanUNet(
        tuple(model_config["block_out_channels"]), time_conditioning=model_config.get("time_conditioning", False)
    )
    weights = Path(weights)
    if weights.is_dir():
        if ema:
            shadow = EMAModel(model.parameters())
            shadow.load_state_dict(torch.load(weights / "custom_checkpoint_0.pkl", weights_only=True))
            shadow.copy_to(model.parameters())
        else:
            model.load_state_dict(load_file(weights / "model.safetensors"))
    else:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def encode_constraints(areas_m2, room_counts, bounds: AreaBounds) -> torch.Tensor:
    """Requested (m², count) pairs -> (n, 2) constraint vectors, normalized as in training."""
    for a in areas_m2:
        if not bounds.low <= a <= bounds.high:
            print(f"warning: {a} m² is outside the training range {bounds.low:.0f}-{bounds.high:.0f} m² and will be clamped")
    return torch.tensor([[normalize_area(a, bounds), c] for a, c in zip(areas_m2, room_counts)], dtype=torch.float32)


@torch.no_grad()
def sample_cfg(
    model: FloorPlanUNet,
    constraints: torch.Tensor,
    guidance_scale: float = 7.5,
    num_inference_steps: int = 50,
    scheduler: str = "ddim",
    seed: int = 0,
    image_size: int = 256,
    timestep_spacing: str = "trailing",
) -> torch.Tensor:
    """Generate one sample per constraint row; returns x_0 estimates (n, 3, H, W) in [-1, 1].

    timestep_spacing "trailing" starts DDIM at t=999. The default "leading" starts at t=980,
    where the cosine schedule still leaves ~3% of the image in x_t: training always saw that
    trace, pure noise has none, and 50-step samples came out speckled (see
    scripts/diagnose_sampler_variants.py).
    """
    device = next(model.parameters()).device
    noise_scheduler = make_noise_scheduler()
    if scheduler == "ddim":
        noise_scheduler = DDIMScheduler.from_config(noise_scheduler.config, timestep_spacing=timestep_spacing)
    elif scheduler == "ddpm":
        noise_scheduler = DDPMScheduler.from_config(noise_scheduler.config, timestep_spacing=timestep_spacing)
    else:
        raise ValueError(f"scheduler must be 'ddim' or 'ddpm', got {scheduler!r}")
    noise_scheduler.set_timesteps(num_inference_steps, device=device)

    n = constraints.shape[0]
    constraints = constraints.to(device)
    uncond = torch.ones(n, 2, dtype=torch.bool, device=device)  # both tokens -> learned null tokens
    generator = torch.Generator().manual_seed(seed)  # CPU generator: same samples on any device
    x = torch.randn((n, 3, image_size, image_size), generator=generator).to(device) * noise_scheduler.init_noise_sigma
    for t in noise_scheduler.timesteps:
        timesteps = torch.full((n,), int(t), device=device, dtype=torch.long)
        eps = model(x, timesteps, constraints)
        if guidance_scale != 1.0:  # at 1 the blend is the conditional prediction itself: skip the second pass
            eps_uncond = model(x, timesteps, constraints, drop=uncond)
            eps = eps_uncond + guidance_scale * (eps - eps_uncond)
        x = noise_scheduler.step(eps, t, x, generator=generator).prev_sample
    return x


def to_masks(x: torch.Tensor) -> np.ndarray:
    """[-1, 1] samples -> (n, 3, H, W) uint8 masks of 0/1 (threshold at 0)."""
    return (x > 0).to(torch.uint8).cpu().numpy()


def measure(mask: np.ndarray, cm_per_px: float) -> tuple[float, int]:
    """(area in m², room count) read from a (3, H, W) mask with topology.find_rooms.

    Rooms are the room-channel regions separated by walls or by the 1 px outline gap;
    area is the sum of their areas. On real plans both match the labels closely (see
    topology.py), so this measures how well a sample follows its constraints.
    """
    rooms = find_rooms(mask, cm_per_px)
    return sum(r.area_m2 for r in rooms), len(rooms)


def render(mask: np.ndarray) -> np.ndarray:
    """(3, H, W) 0/1 mask -> (H, W, 3) RGB image; doors/windows drawn over walls over rooms."""
    rgb = np.empty((*mask.shape[1:], 3), np.uint8)
    rgb[:] = BACKGROUND
    for channel, color in ((ROOM, ROOM_RGB), (WALL, WALL_RGB), (OPENING, OPENING_RGB)):
        rgb[mask[channel].astype(bool)] = color
    return rgb


def save_grid(masks: np.ndarray, captions: list[str], path: Path, cols: int = 2, scale: int = 2) -> Path:
    """Tile rendered masks (2x2 for 4 samples), each upscaled `scale`x with a caption underneath."""
    font = ImageFont.load_default(size=14 * scale // 2)
    caption_h = 44 * scale // 2
    tile_w, tile_h = masks.shape[3] * scale, masks.shape[2] * scale
    rows = -(-len(masks) // cols)
    pad = 6
    grid = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (tile_h + caption_h + pad) + pad), (230, 230, 230))
    draw = ImageDraw.Draw(grid)
    for i, (mask, caption) in enumerate(zip(masks, captions)):
        r, c = divmod(i, cols)
        x0, y0 = pad + c * (tile_w + pad), pad + r * (tile_h + caption_h + pad)
        tile = Image.fromarray(render(mask)).resize((tile_w, tile_h), Image.NEAREST)
        grid.paste(tile, (x0, y0))
        draw.text((x0 + 4, y0 + tile_h + 4), caption, fill=(20, 20, 20), font=font, spacing=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
    return path


def generate_grid(
    model: FloorPlanUNet,
    model_config: dict,
    areas_m2,
    room_counts,
    out: Path,
    guidance_scale: float = 7.5,
    num_inference_steps: int = 50,
    scheduler: str = "ddim",
    seed: int = 0,
    timestep_spacing: str = "trailing",
) -> tuple[Path, list[tuple[float, int]], np.ndarray]:
    """Sample one plan per (area, room count) pair and save the captioned grid.

    Returns the grid path, the measured (area m², room count) per sample, and the (n, 3, H, W) masks.
    """
    bounds = AreaBounds(*model_config["area_bounds_m2"])
    constraints = encode_constraints(areas_m2, room_counts, bounds)
    x = sample_cfg(model, constraints, guidance_scale, num_inference_steps, scheduler, seed,
                   model_config["image_size"], timestep_spacing)
    masks = to_masks(x)
    measured = [measure(m, model_config["cm_per_px"]) for m in masks]
    captions = [
        f"asked: {a:.0f} m2, {c} rooms\ngot:   {ma:.0f} m2, {mc} rooms"
        for a, c, (ma, mc) in zip(areas_m2, room_counts, measured)
    ]
    return save_grid(masks, captions, out), measured, masks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="training output folder (has model_config.json)")
    p.add_argument("--weights", type=Path, help="final/*.pt or checkpoint-<step>/ (default: <run-dir>/final/model_ema.pt)")
    p.add_argument("--no-ema", action="store_true", help="with a checkpoint folder: use the raw instead of the EMA weights")
    p.add_argument("--area-m2", type=float, nargs="+", default=list(DEFAULT_AREAS_M2), help="1 value or 4")
    p.add_argument("--room-count", type=int, nargs="+", default=list(DEFAULT_ROOM_COUNTS), help="1 value or 4")
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--steps", type=int, default=50, help="sampling steps (the DDPM sampler is trained for up to 1000)")
    p.add_argument("--scheduler", choices=("ddim", "ddpm"), default="ddim")
    p.add_argument("--spacing", choices=("trailing", "leading"), default="trailing",
                   help="DDIM timestep spacing: trailing starts at t=999, leading at t=980 (the speckled pre-fix behaviour)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help="grid PNG (default: <run-dir>/samples/grid_g<scale>_s<seed>.png)")
    p.add_argument("--save-masks", type=Path, help="also write each sample's mask PNG here (input for src/utils/topology.py, mesh_generator.py)")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)

    areas, counts = list(args.area_m2), list(args.room_count)
    if len(areas) == 1:
        areas *= 4
    if len(counts) == 1:
        counts *= 4
    if len(areas) != 4 or len(counts) != 4:
        p.error("--area-m2 and --room-count take 1 or 4 values each (one per grid cell)")

    model_config = json.loads((args.run_dir / "model_config.json").read_text())
    weights = args.weights or args.run_dir / "final" / "model_ema.pt"
    device = pick_device(args.cpu)
    model = load_model(weights, model_config, ema=not args.no_ema).to(device)
    out = args.out or args.run_dir / "samples" / f"grid_g{args.guidance_scale:g}_s{args.seed}.png"

    print(f"sampling 4 plans on {device}: {args.scheduler}, {args.steps} steps, guidance {args.guidance_scale}, weights {weights}")
    path, measured, masks = generate_grid(model, model_config, areas, counts, out, args.guidance_scale, args.steps, args.scheduler, args.seed, args.spacing)
    print(f"{'asked m²':>9} {'got m²':>8} {'asked rooms':>12} {'got rooms':>10}")
    for a, c, (ma, mc) in zip(areas, counts, measured):
        print(f"{a:>9.0f} {ma:>8.0f} {c:>12} {mc:>10}")
    print(f"wrote {path}")
    if args.save_masks:
        for i, (mask, a, c) in enumerate(zip(masks, areas, counts)):
            save_mask(mask, args.save_masks / f"sample{i}_{a:.0f}m2_{c}rooms_g{args.guidance_scale:g}_s{args.seed}.png")
        print(f"wrote {len(masks)} masks to {args.save_masks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
