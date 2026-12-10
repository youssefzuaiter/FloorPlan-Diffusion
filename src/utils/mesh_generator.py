"""Extrude a 3-channel floor plan mask into a 3D wall model (.obj) with trimesh.

    python -m src.utils.mesh_generator plan.png --out plan.obj [--height 2.8] [--opening-height 2.1] [--floor]

Walls are channel 0 minus channel 2: door and window pixels are cut out of the walls.
The remaining wall pixels are covered by disjoint axis-aligned rectangles (each row's
runs of wall pixels, merged with identical runs in the rows below), and every rectangle
becomes one box from the floor (z = 0) to the ceiling height. Above each opening a
lintel box closes the wall from the opening height (2.1 m, a standard door head) to the
ceiling. Pass --opening-height equal to --height for full-height gaps. Without lintels,
glazed façades (whole exterior walls of windows, common in this data) vanish entirely.
Doors and windows share channel 2, so windows have no sill.

Units are metres, from the mask's fixed scale (CM_PER_PX). x points right, y points up the
plan (image rows are flipped so the plan isn't mirrored when seen from above), z points up.
The model is centred on its walls. Diagonal walls come out as stair steps, one pixel
(10 cm at the default scale) per step.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

from src.data.svg_parser import CM_PER_PX, OPENING, ROOM, WALL, load_mask

CEILING_HEIGHT_M = 2.8
OPENING_HEIGHT_M = 2.1
FLOOR_THICKNESS_M = 0.1


def _row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) column ranges of consecutive True pixels in a 1-D bool array."""
    edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def pixel_rectangles(pixels: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Cover the True pixels of a (H, W) bool array with disjoint rectangles (row0, col0, row1, col1), ends exclusive.

    A row's runs extend the rectangles above them with exactly the same column range;
    any other run starts a new rectangle.
    """
    open_rects: dict[tuple[int, int], int] = {}  # (col0, col1) -> first row
    rects = []
    for r in range(pixels.shape[0] + 1):
        runs = set(_row_runs(pixels[r])) if r < pixels.shape[0] else set()
        for cols in [c for c in open_rects if c not in runs]:
            rects.append((open_rects.pop(cols), cols[0], r, cols[1]))
        for cols in runs:
            open_rects.setdefault(cols, r)
    return rects


def _boxes(rects, image_height: int, m_per_px: float, z0: float, z1: float) -> list[trimesh.Trimesh]:
    boxes = []
    for r0, c0, r1, c1 in rects:
        center = ((c0 + c1) / 2 * m_per_px, (image_height - (r0 + r1) / 2) * m_per_px, (z0 + z1) / 2)
        extents = ((c1 - c0) * m_per_px, (r1 - r0) * m_per_px, z1 - z0)
        boxes.append(trimesh.creation.box(extents=extents, transform=trimesh.transformations.translation_matrix(center)))
    return boxes


def build_wall_mesh(
    mask: np.ndarray,
    cm_per_px: float = CM_PER_PX,
    height_m: float = CEILING_HEIGHT_M,
    floor: bool = False,
    opening_height_m: float = OPENING_HEIGHT_M,
) -> trimesh.Trimesh:
    """Wall boxes with gaps at doors/windows (up to opening_height_m), optionally on a floor slab."""
    m_per_px = cm_per_px / 100
    walls = mask[WALL].astype(bool) & ~mask[OPENING].astype(bool)
    rects = pixel_rectangles(walls)
    if not rects:
        raise ValueError("the mask has no wall pixels outside doors/windows")
    height = mask.shape[1]
    parts = _boxes(rects, height, m_per_px, 0.0, height_m)
    if opening_height_m < height_m:
        lintels = mask[OPENING].astype(bool) & mask[WALL].astype(bool)
        parts += _boxes(pixel_rectangles(lintels), height, m_per_px, opening_height_m, height_m)
    if floor:
        footprint = mask[WALL].astype(bool) | mask[ROOM].astype(bool) | mask[OPENING].astype(bool)
        parts += _boxes(pixel_rectangles(footprint), height, m_per_px, -FLOOR_THICKNESS_M, 0.0)
    mesh = trimesh.util.concatenate(parts)

    rows, cols = np.nonzero(walls)
    center_x = (cols.min() + cols.max() + 1) / 2 * m_per_px
    center_y = (height - (rows.min() + rows.max() + 1) / 2) * m_per_px
    mesh.apply_translation((-center_x, -center_y, 0.0))
    return mesh


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mask", type=Path, help="3-channel mask PNG (walls/rooms/openings as R/G/B)")
    parser.add_argument("--out", type=Path, help="output .obj (default: next to the mask)")
    parser.add_argument("--height", type=float, default=CEILING_HEIGHT_M, help="wall / ceiling height in metres")
    parser.add_argument("--opening-height", type=float, default=OPENING_HEIGHT_M,
                        help="height of door/window gaps; set to --height for full-height gaps")
    parser.add_argument("--cm-per-px", type=float, default=CM_PER_PX)
    parser.add_argument("--floor", action="store_true", help=f"add a {FLOOR_THICKNESS_M} m floor slab under the plan")
    args = parser.parse_args()

    mesh = build_wall_mesh(load_mask(args.mask), args.cm_per_px, args.height, args.floor, args.opening_height)
    out = args.out or args.mask.with_suffix(".obj")
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out)
    size = mesh.bounds[1] - mesh.bounds[0]
    print(f"{len(mesh.faces) // 12} boxes, {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, "
          f"{size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} m, watertight: {mesh.is_watertight}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
