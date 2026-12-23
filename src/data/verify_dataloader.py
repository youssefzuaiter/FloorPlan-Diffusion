"""Load one batch from the CubiCasa5K DataLoader and print tensor shapes.

    python -m src.data.verify_dataloader [--batch-size 16] [--split train] [--save-grid outputs/samples/batch.png]

The first run builds the mask cache and index from the raw SVGs (see src/data/dataset.py).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.constraints import denormalize_area
from src.data.dataset import PROCESSED_DIR, CubiCasaDataset
from src.data.download_cubicasa import DATASET_DIR


def save_grid(masks: torch.Tensor, path: Path, cols: int = 8) -> None:
    """Tile (B, 3, H, W) 0/1 masks into one RGB image: walls red, rooms green, openings blue."""
    b, _, h, w = masks.shape
    rows = -(-b // cols)
    grid = np.full((rows * (h + 2), cols * (w + 2), 3), 64, np.uint8)
    for i, m in enumerate(masks):
        r, c = divmod(i, cols)
        grid[r * (h + 2) + 1:r * (h + 2) + 1 + h, c * (w + 2) + 1:c * (w + 2) + 1 + w] = (m.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-grid", type=Path, help="also write the batch's masks as one PNG")
    args = parser.parse_args()

    if not (args.processed_dir / "index.csv").exists() and not (args.dataset_dir / "train.txt").exists():
        print(f"no CubiCasa5K under {args.dataset_dir}. Run: python -m src.data.download_cubicasa")
        return 1

    torch.manual_seed(args.seed)  # augmentation draws from the global RNG when num_workers=0
    dataset = CubiCasaDataset(args.split, args.processed_dir, args.dataset_dir)
    if len(dataset) < args.batch_size:
        print(f"{args.split} split has {len(dataset)} floors, fewer than batch size {args.batch_size}")
        return 1
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    batch = next(iter(loader))

    b = dataset.area_bounds
    print(f"dataset: {len(dataset)} floors in split '{args.split}' (augmentation {'on' if dataset.transform else 'off'})")
    print(f"area bounds (train split): {b.low:.1f} .. {b.high:.1f} m², log-normalized to [0, 1]\n")
    print(f"{'key':<12} {'shape':<20} {'dtype':<14} range")
    for key, t in batch.items():
        print(f"{key:<12} {str(tuple(t.shape)):<20} {str(t.dtype):<14} [{t.min().item():.4g}, {t.max().item():.4g}]")

    print("\nfirst constraint vectors [area, room_count]  (area in m²):")
    for c, a in zip(batch["constraints"][:4], batch["area_m2"][:4]):
        print(f"  [{c[0]:.4f}, {c[1]:.0f}]  ({a:.1f} m²)")

    n = args.batch_size
    mask = batch["mask"]
    assert mask.shape == (n, 3, 256, 256) and mask.dtype == torch.float32
    assert set(mask.unique().tolist()) <= {0.0, 1.0}, "mask is not binary"
    assert (mask[:, 1].flatten(1).sum(dim=1) > 0).all(), "a floor has an empty room channel"
    assert batch["constraints"].shape == (n, 2)
    assert torch.equal(batch["constraints"][:, 0], batch["area"])
    assert torch.equal(batch["constraints"][:, 1], batch["room_count"].float())
    assert ((batch["area"] >= 0) & (batch["area"] <= 1)).all()
    assert (batch["room_count"] >= 1).all()
    # Normalization must invert through the same bounds (values outside them are clamped).
    inside = (batch["area_m2"] >= b.low) & (batch["area_m2"] <= b.high)
    recovered = torch.tensor([denormalize_area(a.item(), b) for a in batch["area"]])
    assert torch.allclose(recovered[inside], batch["area_m2"][inside], rtol=1e-4), "area normalization does not round-trip"
    print("\nOK: shapes, dtypes, binary masks, constraint vector, and area round-trip all check out.")

    if args.save_grid:
        save_grid(mask, args.save_grid)
        print(f"wrote {args.save_grid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
