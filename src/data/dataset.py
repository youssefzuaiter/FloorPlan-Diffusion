"""CubiCasa5K floors as 3-channel masks with (area, room_count) constraints.

On first use the Dataset parses every SVG in the official splits once (see
svg_parser), rasterizes each floor to a PNG mask, and records the constraint labels:

    data/processed/cubicasa5k/index.csv      one row per floor kept
    data/processed/cubicasa5k/skipped.csv    floors left out, with the reason
    data/processed/cubicasa5k/meta.json      rasterization settings the cache was built with
    data/processed/cubicasa5k/masks/*.png    walls / rooms / doors+windows as R / G / B

Later runs only read the CSV and the PNGs. To rebuild (e.g. after changing
CM_PER_PX), delete the folder or run:

    python -m src.data.dataset --rebuild
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from src.data.constraints import AreaBounds, normalize_area
from src.data.download_cubicasa import DATASET_DIR, PROJECT_ROOT, SPLITS, read_split
from src.data.svg_parser import CM_PER_PX, IMAGE_SIZE, load_mask, parse_svg, rasterize, save_mask

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "cubicasa5k"


class RandomRot90(torch.nn.Module):
    """Rotate the last two dims by a uniformly random multiple of 90°."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = int(torch.randint(4, ()).item())
        return torch.rot90(x, k, dims=(-2, -1))


def train_transforms() -> v2.Compose:
    """Random flips and 90° rotations.

    Together they reach all 8 symmetries of the square, each with probability 1/8.
    None of them changes area or room count, so the constraint labels stay valid.
    Rotations by other angles or rescaling would break the axis-aligned walls and the
    fixed scale, so they are left out.
    """
    return v2.Compose([v2.RandomHorizontalFlip(p=0.5), v2.RandomVerticalFlip(p=0.5), RandomRot90()])


class CubiCasaDataset(Dataset):
    """CubiCasa5K floors as diffusion-ready masks plus constraint labels.

    One item per floor (multi-floor plans contribute one item per floor). Each item
    is a dict:
        mask         float32 (3, 256, 256), 0/1: walls, rooms, doors/windows
        constraints  float32 (2,), [area, room_count]: the conditioning vector
        area         float32 (), indoor area, log-normalized to [0, 1] with train-split bounds
        area_m2      float32 (), indoor area in m²
        room_count   int64   (), number of indoor spaces on the floor
    """

    def __init__(
        self,
        split: str = "train",
        processed_dir: Path = PROCESSED_DIR,
        dataset_dir: Path = DATASET_DIR,
        augment: bool | None = None,
        area_bounds: AreaBounds | None = None,
    ):
        """augment defaults to True for the train split only. area_bounds defaults to
        the train split's min/max, so every split is normalized on the same scale."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.processed_dir = Path(processed_dir)
        if not (self.processed_dir / "index.csv").exists():
            self.build_index(dataset_dir, self.processed_dir)
        self._check_meta()

        index = pd.read_csv(self.processed_dir / "index.csv")
        self.area_bounds = area_bounds or AreaBounds.from_values(index.loc[index["split"] == "train", "area_m2"])
        self.rows = index[index["split"] == split].reset_index(drop=True)
        self.transform = train_transforms() if (split == "train" if augment is None else augment) else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        row = self.rows.iloc[i]
        mask = torch.from_numpy(load_mask(self.processed_dir / row["mask"])).float()
        if self.transform is not None:
            mask = self.transform(mask).contiguous()
        area = normalize_area(float(row["area_m2"]), self.area_bounds)
        room_count = int(row["room_count"])
        return {
            "mask": mask,
            "constraints": torch.tensor([area, room_count], dtype=torch.float32),
            "area": torch.tensor(area, dtype=torch.float32),
            "area_m2": torch.tensor(row["area_m2"], dtype=torch.float32),
            "room_count": torch.tensor(room_count),
        }

    def _check_meta(self) -> None:
        meta = json.loads((self.processed_dir / "meta.json").read_text())
        if meta["cm_per_px"] != CM_PER_PX or meta["image_size"] != IMAGE_SIZE:
            raise RuntimeError(
                f"{self.processed_dir} was built at {meta['cm_per_px']} cm/px, {meta['image_size']} px, but "
                f"svg_parser now uses {CM_PER_PX} cm/px, {IMAGE_SIZE} px. Rebuild: python -m src.data.dataset --rebuild"
            )

    @staticmethod
    def build_index(dataset_dir: Path = DATASET_DIR, processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
        """Parse every SVG in the official splits; write the masks, index.csv and skipped.csv.

        A floor is skipped when its SVG fails to parse, when it has no indoor rooms, or
        when it is larger than the canvas at CM_PER_PX (shrinking it would break the
        fixed scale that makes pixel area proportional to real area).
        """
        dataset_dir, processed_dir = Path(dataset_dir), Path(processed_dir)
        if not (dataset_dir / "train.txt").exists():
            raise FileNotFoundError(f"no CubiCasa5K under {dataset_dir}; run: python -m src.data.download_cubicasa")
        mask_dir = processed_dir / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)

        rows, skipped = [], []
        plans = [(split, folder) for split in SPLITS for folder in read_split(dataset_dir, split)]
        start = time.monotonic()
        for n, (split, folder) in enumerate(plans, 1):
            plan = folder.relative_to(dataset_dir).as_posix()
            try:
                floors = parse_svg(folder / "model.svg")
            except Exception as e:  # report every bad file instead of stopping the build
                skipped.append({"split": split, "plan": plan, "floor": "", "reason": f"parse error: {e}"})
                continue
            for floor in floors:
                if not floor.rooms:
                    skipped.append({"split": split, "plan": plan, "floor": floor.name, "reason": "no indoor rooms"})
                    continue
                width_m, height_m = floor.extent_cm() / 100
                if not floor.fits(IMAGE_SIZE, CM_PER_PX):
                    skipped.append({"split": split, "plan": plan, "floor": floor.name,
                                    "reason": f"larger than canvas: {width_m:.1f} x {height_m:.1f} m"})
                    continue
                mask_path = Path("masks") / f"{plan.replace('/', '_')}_{floor.name}.png"
                save_mask(rasterize(floor, IMAGE_SIZE, CM_PER_PX), processed_dir / mask_path)
                rows.append({
                    "split": split, "plan": plan, "floor": floor.name, "mask": mask_path.as_posix(),
                    "area_m2": round(floor.area_m2, 4), "room_count": floor.room_count,
                    "width_m": round(width_m, 3), "height_m": round(height_m, 3),
                })
            if n % 500 == 0:
                print(f"  parsed {n}/{len(plans)} plans ({time.monotonic() - start:.0f} s)", flush=True)

        index = pd.DataFrame(rows)
        if not index["mask"].is_unique:  # two floors with the same name in one plan would share a file
            raise RuntimeError(f"duplicate mask paths: {index.loc[index['mask'].duplicated(), 'mask'].tolist()[:5]}")
        pd.DataFrame(skipped, columns=["split", "plan", "floor", "reason"]).to_csv(processed_dir / "skipped.csv", index=False)
        (processed_dir / "meta.json").write_text(json.dumps({"cm_per_px": CM_PER_PX, "image_size": IMAGE_SIZE}) + "\n")
        # Written last, through a temp file: an interrupted build leaves no index the
        # Dataset would trust.
        index.to_csv(processed_dir / "index.csv.tmp", index=False)
        (processed_dir / "index.csv.tmp").rename(processed_dir / "index.csv")

        print(f"indexed {len(index)} floors from {len(plans)} plans -> {processed_dir} "
              f"({len(skipped)} skipped, {time.monotonic() - start:.0f} s)")
        print(index.groupby("split").size().to_string())
        if skipped:
            print("skipped by reason:")
            print(pd.Series([s["reason"].split(":")[0] for s in skipped]).value_counts().to_string())
        return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--rebuild", action="store_true", help="delete the existing cache first")
    args = parser.parse_args()
    if args.rebuild and args.processed_dir.exists():
        shutil.rmtree(args.processed_dir)
    if (args.processed_dir / "index.csv").exists():
        print(f"{args.processed_dir / 'index.csv'} exists; use --rebuild to rebuild it")
        return 0
    CubiCasaDataset.build_index(args.dataset_dir, args.processed_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
