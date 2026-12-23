"""Parse CubiCasa5K SVG annotations and rasterize them into 3-channel masks.

Annotation format, checked against the reference loader
(floortrans/loaders/house.py) and on sample plans (2026-10-07):

- **Units are centimetres.** Room polygons match their own dimension labels
  ("6.02 m x 4.25 m") at 1.000 unit per cm, door openings are ~80 units wide, and
  F1_scaled.png is drawn at 1 px per cm. Every plan therefore shares one scale.
- Each floor is a `<g class="Floorplan Floor-N">`. Multi-floor plans draw their
  floors side by side in one image, so each floor is parsed separately.
- Rooms are `<g class="Space <Type> ...">`, walls `<g id="Wall">`, railings
  `<g id="Railing">`, doors `<g id="Door">` and windows `<g id="Window">` (doors and
  windows sit inside their wall's group). Each outline is the group's direct
  `<polygon>` child, in absolute coordinates. Deeper polygons belong to labels,
  dimension marks, and door panels, and are ignored.

Masks are rasterized at a fixed scale (CM_PER_PX), centred on the floor, so pixel
area stays proportional to real area across plans:

    channel 0  walls
    channel 1  rooms (indoor spaces; OUTDOOR_TYPES and railings are not drawn), each
               with its outline left empty: a 1 px gap separates rooms that touch
               without a wall between them (open kitchen / living room / entry), so
               every annotated room stays a separate region and room_count can be
               read back from the image
    channel 2  doors and windows

    python -m src.data.svg_parser data/raw/cubicasa5k/high_quality/1245/model.svg --preview floor.png
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from bs4 import BeautifulSoup
from PIL import Image

IMAGE_SIZE = 256
CM_PER_PX = 10.0
WALL, ROOM, OPENING = 0, 1, 2
CHANNEL_NAMES = ("walls", "rooms", "doors/windows")

# Space types that are not indoor floor area: excluded from the room channel, the
# area, and the room count. Carports are open-sided shelters on posts; drawn as rooms
# they were wall-less regions (36 of the 94 span flags on real val/test floors).
OUTDOOR_TYPES = frozenset({"Outdoor", "CarPort"})
# Spaces smaller than this are annotation slivers (12 of 1,110 sampled spaces are under
# 0.05 m²); the smallest real closets start around 0.3 m². They are not drawn or counted.
MIN_ROOM_M2 = 0.25

_SUBPIXEL_BITS = 4  # cv2.fillPoly fixed-point precision: 1/16 px


@dataclass(frozen=True, eq=False)
class Room:
    type: str            # raw CubiCasa space type, e.g. "Bedroom"
    polygon: np.ndarray  # (N, 2) float, x/y in cm

    @property
    def area_m2(self) -> float:
        return polygon_area(self.polygon) / 1e4


@dataclass(frozen=True, eq=False)
class Floor:
    name: str                          # e.g. "Floor-1"
    rooms: tuple[Room, ...]            # indoor spaces only
    walls: tuple[np.ndarray, ...]
    openings: tuple[np.ndarray, ...]   # doors and windows

    @property
    def area_m2(self) -> float:
        """Indoor floor area: the summed area of the room polygons."""
        return sum(r.area_m2 for r in self.rooms)

    @property
    def room_count(self) -> int:
        return len(self.rooms)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(min_xy, max_xy) in cm over everything that gets drawn."""
        pts = np.concatenate([*self.walls, *(r.polygon for r in self.rooms), *self.openings])
        return pts.min(axis=0), pts.max(axis=0)

    def extent_cm(self) -> np.ndarray:
        lo, hi = self.bounds()
        return hi - lo

    def fits(self, size: int = IMAGE_SIZE, cm_per_px: float = CM_PER_PX) -> bool:
        return bool((self.extent_cm() <= size * cm_per_px).all())


def polygon_area(points: np.ndarray) -> float:
    """Shoelace area of a simple polygon, in squared input units."""
    x, y = points[:, 0], points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def parse_points(text: str) -> np.ndarray:
    """'x1,y1 x2,y2 ...' (trailing space allowed) -> (N, 2) float array."""
    values = [float(v) for v in re.split(r"[\s,]+", text.strip()) if v]
    if len(values) < 6 or len(values) % 2:
        raise ValueError(f"not a polygon point list: {text[:80]!r}")
    return np.array(values, dtype=np.float64).reshape(-1, 2)


def _outline(group) -> np.ndarray | None:
    polygon = group.find("polygon", recursive=False)
    return parse_points(polygon["points"]) if polygon is not None else None


def _classes(tag) -> list[str]:
    return tag.get("class", "").split()


def _parse_floor(name: str, root) -> Floor:
    rooms, walls, openings = [], [], []
    for g in root.find_all("g"):
        classes, gid = _classes(g), g.get("id")
        if classes[:1] == ["Space"] and len(classes) > 1:
            outline = _outline(g)
            if outline is not None and classes[1] not in OUTDOOR_TYPES:
                room = Room(classes[1], outline)
                if room.area_m2 >= MIN_ROOM_M2:
                    rooms.append(room)
        elif gid == "Wall":
            if (outline := _outline(g)) is not None:
                walls.append(outline)
        elif gid in ("Door", "Window"):
            if (outline := _outline(g)) is not None:
                openings.append(outline)
    return Floor(name, tuple(rooms), tuple(walls), tuple(openings))


def parse_svg(path: str | Path) -> list[Floor]:
    """All floors in a CubiCasa model.svg, in document order."""
    soup = BeautifulSoup(Path(path).read_bytes(), "lxml-xml")
    floor_groups = [g for g in soup.find_all("g") if _classes(g)[:1] == ["Floorplan"]]
    if not floor_groups:
        if soup.svg is None:
            raise ValueError(f"{path}: no <svg> root")
        return [_parse_floor("Floor-1", soup.svg)]
    return [_parse_floor(_classes(g)[-1], g) for g in floor_groups]


def rasterize(floor: Floor, size: int = IMAGE_SIZE, cm_per_px: float = CM_PER_PX) -> np.ndarray:
    """Draw a floor into a (3, size, size) uint8 mask of 0/1, centred, at cm_per_px.

    Geometry beyond the canvas is clipped; check floor.fits() first to skip such floors.
    """
    lo, hi = floor.bounds()
    center = (lo + hi) / 2
    scale = 1 << _SUBPIXEL_BITS
    mask = np.zeros((3, size, size), np.uint8)
    layers = ((WALL, floor.walls), (ROOM, [r.polygon for r in floor.rooms]), (OPENING, floor.openings))
    for channel, polygons in layers:
        for poly in polygons:
            # Pixel i covers [i, i+1), so its centre (where OpenCV samples) is at i + 0.5.
            px = (poly - center) / cm_per_px + size / 2 - 0.5
            # One polygon per call: fillPoly leaves overlaps between polygons of the
            # same call unfilled (even-odd rule), and walls overlap at every junction.
            cv2.fillPoly(mask[channel], [np.round(px * scale).astype(np.int32)], 1, cv2.LINE_8, _SUBPIXEL_BITS)
    # Clear every room's outline after all rooms are filled, so no later fill covers it.
    # Neighbouring rooms share an edge, so this leaves a 1 px gap between them.
    for room in floor.rooms:
        px = (room.polygon - center) / cm_per_px + size / 2 - 0.5
        cv2.polylines(mask[ROOM], [np.round(px * scale).astype(np.int32)], True, 0, 1, cv2.LINE_8, _SUBPIXEL_BITS)
    return mask


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    """Write a (3, H, W) 0/1 mask as an RGB PNG: walls red, rooms green, openings blue."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.transpose(1, 2, 0) * 255).astype(np.uint8), "RGB").save(path)


def load_mask(path: str | Path) -> np.ndarray:
    """Inverse of save_mask: RGB PNG -> (3, H, W) uint8 of 0/1."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return (rgb > 127).astype(np.uint8).transpose(2, 0, 1).copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("svg", type=Path)
    parser.add_argument("--preview", type=Path, help="write each floor's mask as PNG (suffix _<floor> added)")
    parser.add_argument("--cm-per-px", type=float, default=CM_PER_PX)
    args = parser.parse_args()

    for floor in parse_svg(args.svg):
        w, h = floor.extent_cm() / 100
        print(f"{floor.name}: {floor.room_count} rooms, {floor.area_m2:.1f} m², extent {w:.1f} x {h:.1f} m, "
              f"{len(floor.walls)} walls, {len(floor.openings)} doors/windows"
              + ("" if floor.fits(cm_per_px=args.cm_per_px) else "  [does not fit the canvas]"))
        if not floor.rooms:
            continue
        mask = rasterize(floor, cm_per_px=args.cm_per_px)
        print("  mask", mask.shape, mask.dtype, "pixels per channel:",
              dict(zip(CHANNEL_NAMES, mask.reshape(3, -1).sum(axis=1).tolist())))
        if args.preview:
            out = args.preview.with_name(f"{args.preview.stem}_{floor.name}{args.preview.suffix}")
            save_mask(mask, out)
            print("  wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
