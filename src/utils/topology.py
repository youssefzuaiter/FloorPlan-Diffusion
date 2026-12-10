"""Rooms and room adjacency from a 3-channel floor plan mask (walls, rooms, doors/windows).

    python -m src.utils.topology plan.png [--preview graph.png]

Rooms: contour detection on channel 1 after removing wall pixels. Each 4-connected
region is one room, with its contour, centroid and area. Rooms are separated either
by walls, or by the 1 px gap the rasterizer leaves along every room outline, which
keeps open-plan spaces (kitchen / living room / entry with no wall between) apart.
Area is the region's pixel count plus half its boundary pixels: the cleared outline
runs along the true room edge, so half of it lies inside the room. On real plans this
estimate is within ±2.5% of the annotated area (p5–p95).

Adjacency: two rooms are adjacent when they share a boundary of at least
MIN_SHARED_M:
- a wall: growing both rooms by about half the thickest wall makes them meet on wall
  pixels (channel 0);
- an open boundary: they meet across the 1-2 px outline gap, off the walls.
Rooms that only touch at a corner, or have another room or a corridor between them,
are not adjacent.

Access: adjacent rooms you can walk between, because the shared wall has a door or
window (channel 2) in it, or the boundary is open.
"""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.data.svg_parser import CM_PER_PX, MIN_ROOM_M2, OPENING, ROOM, WALL, load_mask

# Regions below this are noise. Half the smallest labelled room, to allow for pixelization.
MIN_DETECTED_ROOM_M2 = MIN_ROOM_M2 / 2
MAX_WALL_CM = 40.0   # thickest wall two adjacent rooms may be separated by
MIN_SHARED_M = 0.5   # shorter shared stretches (corner touches) don't count
OPEN_GAP_PX = 2      # how far rooms grow to meet across the outline gap

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


@dataclass(frozen=True, eq=False)
class Room:
    id: int
    contour: np.ndarray              # (N, 2) int, x/y pixel coordinates of the outer boundary
    center: tuple[float, float]      # centroid (x, y) in pixels
    area_px: int                     # pixels in the region
    area_m2: float                   # (area_px + boundary_px / 2) in m²
    bbox: tuple[int, int, int, int]  # x, y, width, height in pixels
    mask: np.ndarray                 # (H, W) bool, this room's pixels


@dataclass(frozen=True, eq=False)
class ConnectivityGraph:
    rooms: list[Room]
    adjacency: np.ndarray  # (n, n) uint8, 1 where two rooms share a wall or an open boundary
    access: np.ndarray     # (n, n) uint8, 1 where you can walk between them (door, or open boundary)


def find_rooms(mask: np.ndarray, cm_per_px: float = CM_PER_PX) -> list[Room]:
    """Distinct rooms in channel 1 (minus walls), largest first."""
    interior = (mask[ROOM].astype(bool) & ~mask[WALL].astype(bool)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    px_m2 = (cm_per_px / 100) ** 2
    rooms = []
    for label in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
        room_mask = labels == label
        as_u8 = room_mask.astype(np.uint8)
        area_px = int(stats[label, cv2.CC_STAT_AREA])
        boundary_px = int((room_mask & ~cv2.erode(as_u8, _CROSS).astype(bool)).sum())
        area_m2 = (area_px + boundary_px / 2) * px_m2
        if area_m2 < MIN_DETECTED_ROOM_M2:
            continue
        contours, _ = cv2.findContours(as_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = cv2.moments(as_u8, binaryImage=True)
        rooms.append(Room(
            id=len(rooms),
            contour=max(contours, key=cv2.contourArea).reshape(-1, 2),
            center=(m["m10"] / m["m00"], m["m01"] / m["m00"]),
            area_px=area_px,
            area_m2=area_m2,
            bbox=tuple(int(v) for v in stats[label, :4]),
            mask=room_mask,
        ))
    return rooms


def _long_enough(shared: np.ndarray, min_extent: float) -> bool:
    ys, xs = np.nonzero(shared)
    return len(xs) > 0 and max(np.ptp(xs), np.ptp(ys)) + 1 >= min_extent


def extract_connectivity_graph(mask: np.ndarray, cm_per_px: float = CM_PER_PX) -> ConnectivityGraph:
    """Rooms plus their adjacency matrix (shared wall or open boundary) and access matrix."""
    rooms = find_rooms(mask, cm_per_px)
    n = len(rooms)
    adjacency = np.zeros((n, n), np.uint8)
    access = np.zeros((n, n), np.uint8)
    walls, openings = mask[WALL].astype(bool), mask[OPENING].astype(bool)

    reach = math.ceil(MAX_WALL_CM / cm_per_px / 2) + 1  # px each room grows into a wall
    wall_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * reach + 1, 2 * reach + 1))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * OPEN_GAP_PX + 1, 2 * OPEN_GAP_PX + 1))
    into_walls = [cv2.dilate(r.mask.astype(np.uint8), wall_kernel).astype(bool) & walls for r in rooms]
    into_gaps = [cv2.dilate(r.mask.astype(np.uint8), open_kernel).astype(bool) & ~walls for r in rooms]
    # A corner touch makes a blob about as wide as the growth; a real shared boundary is longer.
    min_shared_px = MIN_SHARED_M * 100 / cm_per_px

    for i in range(n):
        x0, y0, w0, h0 = rooms[i].bbox
        for j in range(i + 1, n):
            x1, y1, w1, h1 = rooms[j].bbox
            if x1 > x0 + w0 + 2 * reach or x0 > x1 + w1 + 2 * reach or y1 > y0 + h0 + 2 * reach or y0 > y1 + h1 + 2 * reach:
                continue  # bounding boxes too far apart to share anything
            open_boundary = _long_enough(into_gaps[i] & into_gaps[j], min_shared_px + OPEN_GAP_PX)
            shared_wall = into_walls[i] & into_walls[j]
            wall_boundary = _long_enough(shared_wall, min_shared_px + reach)
            if open_boundary or wall_boundary:
                adjacency[i, j] = adjacency[j, i] = 1
            if open_boundary or (wall_boundary and (shared_wall & openings).any()):
                access[i, j] = access[j, i] = 1
    return ConnectivityGraph(rooms, adjacency, access)


def draw_graph(mask: np.ndarray, graph: ConnectivityGraph, scale: int = 3) -> np.ndarray:
    """RGB preview: walls grey, room contours green, ids at room centres; walkable edges orange, wall-only edges grey."""
    h, w = mask.shape[1:]
    img = np.full((h * scale, w * scale, 3), 255, np.uint8)
    img[np.kron(mask[WALL], np.ones((scale, scale), np.uint8)).astype(bool)] = (170, 170, 170)
    for room in graph.rooms:
        cv2.polylines(img, [room.contour * scale + scale // 2], True, (90, 160, 90), 1)
    centers = [(int(r.center[0] * scale), int(r.center[1] * scale)) for r in graph.rooms]
    for i, j in zip(*np.nonzero(np.triu(graph.adjacency))):
        walkable = graph.access[i, j]
        cv2.line(img, centers[i], centers[j], (240, 140, 40) if walkable else (120, 120, 120), 2 if walkable else 1, cv2.LINE_AA)
    for room, c in zip(graph.rooms, centers):
        cv2.circle(img, c, 9, (40, 90, 200), -1, cv2.LINE_AA)
        cv2.putText(img, str(room.id), (c[0] - 4 * len(str(room.id)), c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mask", type=Path, help="3-channel mask PNG (walls/rooms/openings as R/G/B)")
    parser.add_argument("--cm-per-px", type=float, default=CM_PER_PX)
    parser.add_argument("--preview", type=Path, help="write the room graph drawn over the plan")
    args = parser.parse_args()

    mask = load_mask(args.mask)
    graph = extract_connectivity_graph(mask, args.cm_per_px)
    print(f"{len(graph.rooms)} rooms, {sum(r.area_m2 for r in graph.rooms):.1f} m²")
    for r in graph.rooms:
        print(f"  room {r.id:>2}: center ({r.center[0]:6.1f}, {r.center[1]:6.1f}) px, {r.area_m2:6.1f} m²")
    np.set_printoptions(linewidth=200)
    print("adjacency (shared wall or open boundary):")
    print(graph.adjacency)
    print("access (door or open boundary):")
    print(graph.access)
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.preview), cv2.cvtColor(draw_graph(mask, graph), cv2.COLOR_RGB2BGR))
        print(f"wrote {args.preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
