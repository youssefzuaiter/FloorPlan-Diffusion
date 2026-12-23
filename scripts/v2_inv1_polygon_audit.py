"""v2 Investigation 1: is CubiCasa5K usable as a polygon (room-level) dataset?

For every floor kept by the v1 pipeline (data/processed/cubicasa5k/index.csv) this script re-parses the
SVG and measures, without any model:

A. Label integrity: polygon room count and area equal the v1 labels.
B. Polygon validity: vertex counts, self-intersections, axis-aligned (orthogonal) rooms, rectangles and
   L-shapes, very thin rooms (shortest bounding-box side), room types.
C. Layout coherence: overlap between rooms, and gaps (floor area inside the outer boundary covered by
   neither a room nor a wall), measured on a 5 cm raster.
D. Round trip through the v1 pixel pipeline: polygons -> v1 rasterizer -> v1 reader, room count and area
   compared with the polygon labels (the G1 gate of docs/v1_review_and_v2_plan.md).

Pre-registered G1 pass rule (written before running): on the validation split, room count correct on
>= 95 % of floors and area within 2 % on >= 98 % of floors (part D). Parts A-C are descriptive.

Usage: python scripts/v2_inv1_polygon_audit.py [--splits train,val,test] [--out outputs/v2/inv1]
Runs on one CPU core; about a few minutes for all floors.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.data.svg_parser import CM_PER_PX, IMAGE_SIZE, parse_svg, polygon_area, rasterize
from src.utils.topology import find_rooms

RAW = Path("data/raw/cubicasa5k")
INDEX = Path("data/processed/cubicasa5k/index.csv")
FINE_CM = 5.0  # raster resolution for overlap and gap measurement
AXIS_TOL_DEG = 1.0


def simplify(poly: np.ndarray, tol_cm: float = 0.5) -> np.ndarray:
    """Drop repeated and collinear vertices (distance to the neighbours' line below tol)."""
    pts = [p for i, p in enumerate(poly) if i == 0 or np.linalg.norm(p - poly[i - 1]) > 1e-6]
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) <= 1e-6:
        pts.pop()
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            ac = c - a
            n = np.linalg.norm(ac)
            d = abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / n if n > 0 else 0.0
            if d < tol_cm:
                pts.pop(i)
                changed = True
                break
    return np.array(pts)


def _segments_cross(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    o1, o2, o3, o4 = orient(p1, p2, p3), orient(p1, p2, p4), orient(p3, p4, p1), orient(p3, p4, p2)
    return o1 * o2 < 0 and o3 * o4 < 0


def self_intersects(poly: np.ndarray) -> bool:
    n = len(poly)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_cross(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]):
                return True
    return False


def orthogonal(poly: np.ndarray) -> bool:
    for i in range(len(poly)):
        d = poly[(i + 1) % len(poly)] - poly[i]
        ang = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
        if min(ang, 90 - ang) > AXIS_TOL_DEG:
            return False
    return True


def shape_class(poly: np.ndarray) -> str:
    n = len(poly)
    if not orthogonal(poly):
        return "non-orthogonal"
    return {4: "rectangle", 6: "L-shape"}.get(n, f"orthogonal, {n} corners" if n <= 12 else "orthogonal, >12 corners")


def coherence(floor) -> tuple[float, float, float]:
    """(overlap m², gap m², room area m²) on a FINE_CM raster."""
    lo, hi = floor.bounds()
    w, h = (np.ceil((hi - lo) / FINE_CM).astype(int) + 4)
    def to_px(poly):
        return np.round(((poly - lo) / FINE_CM + 2) * 16).astype(np.int32)
    count = np.zeros((h, w), np.uint8)
    for r in floor.rooms:
        layer = np.zeros((h, w), np.uint8)
        cv2.fillPoly(layer, [to_px(r.polygon)], 1, cv2.LINE_8, 4)
        count += layer
    walls = np.zeros((h, w), np.uint8)
    for wpoly in floor.walls:
        cv2.fillPoly(walls, [to_px(wpoly)], 1, cv2.LINE_8, 4)
    covered = ((count > 0) | (walls > 0)).astype(np.uint8)
    # outer boundary: fill the holes of everything drawn
    flood = covered.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 1)
    inside = covered | (1 - flood)
    gap = inside & (1 - covered)
    px = (FINE_CM / 100) ** 2
    return float((count > 1).sum() * px), float(gap.sum() * px), float((count > 0).sum() * px)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--out", default="outputs/v2/inv1")
    args = ap.parse_args()
    splits = set(args.splits.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with INDEX.open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in splits]
    by_plan = defaultdict(list)
    for r in rows:
        by_plan[r["plan"]].append(r)

    per_floor, per_room = [], []
    t0 = time.monotonic()
    for k, (plan, floor_rows) in enumerate(by_plan.items(), 1):
        floors = {f.name: f for f in parse_svg(RAW / plan / "model.svg")}
        for r in floor_rows:
            fl = floors[r["floor"]]
            overlap, gap, room_area = coherence(fl)
            mask = rasterize(fl, IMAGE_SIZE, CM_PER_PX)
            found = find_rooms(mask, CM_PER_PX)
            read_area = sum(x.area_m2 for x in found)
            n_invalid = 0
            for room in fl.rooms:
                poly = simplify(room.polygon)
                bad = len(poly) < 3 or self_intersects(poly)
                n_invalid += bad
                x0, y0 = poly.min(0) if len(poly) else (0, 0)
                x1, y1 = poly.max(0) if len(poly) else (0, 0)
                per_room.append({
                    "split": r["split"], "type": room.type, "area_m2": room.area_m2,
                    "corners": len(poly), "shape": "invalid" if bad else shape_class(poly),
                    "short_side_m": min(x1 - x0, y1 - y0) / 100, "long_side_m": max(x1 - x0, y1 - y0) / 100,
                    "fill": polygon_area(poly) / max((x1 - x0) * (y1 - y0), 1e-9),
                })
            per_floor.append({
                "split": r["split"], "plan": plan, "floor": r["floor"],
                "label_rooms": int(r["room_count"]), "label_area": float(r["area_m2"]),
                "poly_rooms": fl.room_count, "poly_area": fl.area_m2,
                "read_rooms": len(found), "read_area": read_area,
                "overlap_m2": overlap, "gap_m2": gap, "room_raster_m2": room_area, "invalid_polys": n_invalid,
            })
        if k % 500 == 0:
            print(f"{k}/{len(by_plan)} plans, {time.monotonic() - t0:.0f} s", flush=True)

    with (out / "floors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_floor[0]))
        w.writeheader()
        w.writerows(per_floor)
    with (out / "rooms.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_room[0]))
        w.writeheader()
        w.writerows(per_room)

    def pct(x):
        return round(100 * float(np.mean(x)), 2)

    summary = {"floors": len(per_floor), "rooms": len(per_room), "seconds": round(time.monotonic() - t0)}
    for split in sorted(splits) + ["all"]:
        F = [p for p in per_floor if split == "all" or p["split"] == split]
        if not F:
            continue
        lab_r = np.array([p["label_rooms"] for p in F]); pol_r = np.array([p["poly_rooms"] for p in F])
        lab_a = np.array([p["label_area"] for p in F]); pol_a = np.array([p["poly_area"] for p in F])
        rd_r = np.array([p["read_rooms"] for p in F]); rd_a = np.array([p["read_area"] for p in F])
        ov = np.array([p["overlap_m2"] for p in F]); gp = np.array([p["gap_m2"] for p in F])
        ra = np.array([p["room_raster_m2"] for p in F])
        summary[split] = {
            "floors": len(F),
            "A_labels_rooms_equal_pct": pct(lab_r == pol_r),
            "A_labels_area_within_0.1pct": pct(np.abs(pol_a - lab_a) / lab_a <= 0.001),
            "D_roundtrip_rooms_exact_pct": pct(rd_r == pol_r),
            "D_roundtrip_rooms_within1_pct": pct(np.abs(rd_r - pol_r) <= 1),
            "D_roundtrip_area_within2_pct": pct(np.abs(rd_a - pol_a) / pol_a <= 0.02),
            "D_roundtrip_area_ratio_median": round(float(np.median(rd_a / pol_a)), 4),
            "C_floors_with_overlap_over_0.5m2_pct": pct(ov > 0.5),
            "C_overlap_share_median_pct": round(100 * float(np.median(ov / ra)), 3),
            "C_floors_with_gap_over_1m2_pct": pct(gp > 1.0),
            "C_gap_share_median_pct": round(100 * float(np.median(gp / ra)), 3),
            "B_floors_with_invalid_polygon_pct": pct(np.array([p["invalid_polys"] for p in F]) > 0),
        }
        R = [x for x in per_room if split == "all" or x["split"] == split]
        shapes = Counter(x["shape"] for x in R)
        summary[split]["B_room_shapes_pct"] = {s: round(100 * c / len(R), 2) for s, c in shapes.most_common()}
        short = np.array([x["short_side_m"] for x in R])
        summary[split]["B_rooms_short_side_under_0.9m_pct"] = pct(short < 0.9)
        summary[split]["B_room_types_top20"] = dict(Counter(x["type"] for x in R).most_common(20))
        summary[split]["B_distinct_room_types"] = len({x["type"] for x in R})
    val = summary.get("val")
    if val:
        summary["G1_pass"] = bool(val["D_roundtrip_rooms_exact_pct"] >= 95 and val["D_roundtrip_area_within2_pct"] >= 98)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
