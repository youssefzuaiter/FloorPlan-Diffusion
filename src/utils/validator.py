"""Rule checks on a 3-channel floor plan mask (walls, rooms, doors/windows).

    python -m src.utils.validator plan.png [--preview flagged.png]

DesignValidator runs three checks on the rooms and room graph from topology.py and
validate_all() returns 'VALID' or a list of violation strings:

- check_topology: every room is reachable from every other through the adjacency
  matrix (shared wall or open boundary). With require_door_access=True, reachability
  uses the access matrix instead (doors and open boundaries only), which is stricter.
- check_code_compliance: the plan has at least min_habitable_rooms (1) rooms of
  min_room_area_m2 (8 m²) or more. The 8 m² minimum is for habitable rooms, and the mask
  has no room types, so it is not applied to every room: on real plans 55% of rooms are
  under 8 m² (baths, closets, entries), while 0% of living rooms and 8% of bedrooms are.
  Per room, the rule failed 98% of real val+test floors; at plan level they pass 99.4%,
  and plans broken into small fragments still fail.
- check_structural_feasibility: no unsupported span over max_span_m (10 m). For every
  room pixel the clear distance between the walls on either side is measured along its
  row and its column, i.e. between parallel walls. A floor or roof spans the shorter of
  the two, so a pixel is unsupported when *both* exceed the limit. Walls with doors or
  windows in them still count as support (there is a lintel above the opening). A run
  that reaches the canvas edge or leaves the plan without meeting a wall has no support
  on that side.

These are screening heuristics on a 2D raster, not structural analysis or code
certification: bearing walls, beams, columns and materials are not known.
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.data.svg_parser import CM_PER_PX, OPENING, ROOM, WALL, load_mask
from src.utils.topology import ConnectivityGraph, extract_connectivity_graph

MIN_ROOM_AREA_M2 = 8.0
MIN_HABITABLE_ROOMS = 1
MAX_SPAN_M = 10.0


def _clear_spans(supports: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """For each pixel, the length (px) of the run of non-support pixels along its row
    that contains it, if that run is bounded by support on both ends and stays inside
    the plan; np.inf otherwise (no support on one side). Support pixels get 0."""
    h, w = supports.shape
    spans = np.zeros((h, w), np.float64)
    for r in range(h):
        row, ins = supports[r], inside[r]
        c = 0
        while c < w:
            if row[c]:
                c += 1
                continue
            start = c
            while c < w and not row[c]:
                c += 1
            bounded = start > 0 and c < w and ins[start:c].all()
            spans[r, start:c] = (c - start) if bounded else np.inf
    return spans


class DesignValidator:
    def __init__(
        self,
        mask: np.ndarray,
        cm_per_px: float = CM_PER_PX,
        min_room_area_m2: float = MIN_ROOM_AREA_M2,
        min_habitable_rooms: int = MIN_HABITABLE_ROOMS,
        max_span_m: float = MAX_SPAN_M,
        require_door_access: bool = False,
    ):
        self.mask = mask
        self.cm_per_px = cm_per_px
        self.min_room_area_m2 = min_room_area_m2
        self.min_habitable_rooms = min_habitable_rooms
        self.max_span_m = max_span_m
        self.require_door_access = require_door_access
        self.graph: ConnectivityGraph = extract_connectivity_graph(mask, cm_per_px)
        self.unsupported = np.zeros(mask.shape[1:], bool)  # filled by check_structural_feasibility

    @property
    def rooms(self):
        return self.graph.rooms

    def _where(self, room) -> str:
        m = self.cm_per_px / 100
        return f"Room {room.id} ({room.area_m2:.1f} m² at x={room.center[0] * m:.1f} m, y={room.center[1] * m:.1f} m)"

    def check_topology(self) -> list[str]:
        """Rooms not reachable from the largest room through the adjacency (or access) matrix."""
        if not self.rooms:
            return ["No rooms found in the plan"]
        links = self.graph.access if self.require_door_access else self.graph.adjacency
        seen, queue = {0}, deque([0])  # room 0 is the largest
        while queue:
            i = queue.popleft()
            for j in np.flatnonzero(links[i]):
                if j not in seen:
                    seen.add(int(j))
                    queue.append(int(j))
        how = "through a door or open boundary" if self.require_door_access else "through shared walls or open boundaries"
        return [f"{self._where(r)} is not reachable from the rest of the plan {how}"
                for r in self.rooms if r.id not in seen]

    def check_code_compliance(self) -> list[str]:
        """Fewer rooms than min_habitable_rooms reach the minimum habitable area."""
        habitable = [r for r in self.rooms if r.area_m2 >= self.min_room_area_m2]
        if not self.rooms or len(habitable) >= self.min_habitable_rooms:
            return []  # an empty plan is already reported by check_topology
        largest = max((r.area_m2 for r in self.rooms), default=0.0)
        return [f"{len(habitable)} of {len(self.rooms)} rooms reach the {self.min_room_area_m2:g} m² habitable minimum "
                f"(need at least {self.min_habitable_rooms}; largest room {largest:.1f} m²)"]

    def check_structural_feasibility(self) -> list[str]:
        """Rooms containing floor area whose clear span between parallel walls exceeds the limit in both directions."""
        supports = self.mask[WALL].astype(bool) | self.mask[OPENING].astype(bool)
        # Inside the plan: rooms plus the outline gaps between them (closing fills 1-2 px gaps).
        inside = cv2.morphologyEx(self.mask[ROOM], cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) | supports
        horizontal = _clear_spans(supports, inside)
        vertical = _clear_spans(supports.T, inside.T).T
        m = self.cm_per_px / 100
        shorter = np.minimum(horizontal, vertical) * m  # the direction a floor would span
        room_pixels = np.zeros_like(supports)
        for room in self.rooms:
            room_pixels |= room.mask
        self.unsupported = (shorter > self.max_span_m) & room_pixels
        violations = []
        for room in self.rooms:
            flagged = self.unsupported & room.mask
            if flagged.any():
                worst = shorter[flagged].max()
                span = "not enclosed by walls in either direction" if np.isinf(worst) else f"{worst:.1f} m between walls"
                violations.append(f"{self._where(room)} has an unsupported span over {self.max_span_m:g} m "
                                  f"({span}, {flagged.sum() * m * m:.1f} m² affected)")
        return violations

    def validate_all(self) -> str | list[str]:
        """'VALID' if every check passes, else all violation strings in check order."""
        violations = self.check_topology() + self.check_code_compliance() + self.check_structural_feasibility()
        return violations or "VALID"


def draw_violations(validator: DesignValidator, scale: int = 3) -> np.ndarray:
    """RGB preview: walls grey, rooms light green, rooms under the area minimum yellow,
    unreachable rooms blue, unsupported span area red; when the plan lacks a
    habitable room, rooms under the minimum are yellow."""
    mask = validator.mask
    img = np.full((*mask.shape[1:], 3), 255, np.uint8)
    small = ({r.id for r in validator.rooms if r.area_m2 < validator.min_room_area_m2}
             if validator.check_code_compliance() else set())
    unreachable = {int(v.split()[1]) for v in validator.check_topology() if v.startswith("Room ")}
    for room in validator.rooms:
        color = (120, 160, 230) if room.id in unreachable else (250, 220, 110) if room.id in small else (200, 230, 200)
        img[room.mask] = color
    img[mask[WALL].astype(bool)] = (90, 90, 90)
    img[validator.unsupported] = (225, 60, 60)
    return np.kron(img, np.ones((scale, scale, 1), np.uint8))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mask", type=Path, help="3-channel mask PNG (walls/rooms/openings as R/G/B)")
    parser.add_argument("--cm-per-px", type=float, default=CM_PER_PX)
    parser.add_argument("--min-room-area", type=float, default=MIN_ROOM_AREA_M2, help="habitable minimum, m²")
    parser.add_argument("--min-habitable-rooms", type=int, default=MIN_HABITABLE_ROOMS,
                        help="rooms that must reach --min-room-area")
    parser.add_argument("--max-span", type=float, default=MAX_SPAN_M, help="m")
    parser.add_argument("--require-door-access", action="store_true", help="reachability through doors/open boundaries only")
    parser.add_argument("--preview", type=Path, help="write the plan with violations highlighted")
    args = parser.parse_args()

    validator = DesignValidator(load_mask(args.mask), args.cm_per_px, args.min_room_area, args.min_habitable_rooms,
                                args.max_span, args.require_door_access)
    result = validator.validate_all()
    if result == "VALID":
        print("VALID")
    else:
        print(f"{len(result)} violation(s):")
        for v in result:
            print(f"  - {v}")
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.preview), cv2.cvtColor(draw_violations(validator), cv2.COLOR_RGB2BGR))
        print(f"wrote {args.preview}")
    return 0 if result == "VALID" else 1


if __name__ == "__main__":
    sys.exit(main())
