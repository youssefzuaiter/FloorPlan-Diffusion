"""v2 data: CubiCasa5K floors as lists of typed, right-angled room polygons.

Owner decisions of 22 Dec 2026 (docs/v2_inv1_results.md):
- room count and area are measured on the polygons;
- overlaps are clipped (the smaller room keeps the shared part); floors with more than 2 m² of overlap or of gap
  are dropped and counted;
- untyped rooms form the group "other";
- angled rooms are approximated by right-angled (orthogonal) polygons.

Build: python -m src.v2.data            -> data/processed/v2/{floors.jsonl, skipped.csv, meta.json}
Each line of floors.jsonl: split, plan, floor, area_m2 (sum of room areas after cleaning), rooms
[{type, group, corners [[x, y] in metres, centred on the floor]}].
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from src.data.svg_parser import parse_svg

RAW = Path("data/raw/cubicasa5k")
V1_INDEX = Path("data/processed/cubicasa5k/index.csv")
OUT = Path("data/processed/v2")

GROUPS = ("other", "living", "bedroom", "kitchen", "dining", "bath", "entry", "closet", "storage", "utility", "garage")
TYPE_TO_GROUP = {
    "LivingRoom": "living", "Den": "living", "RecreationRoom": "living", "Library": "living", "Office": "living",
    "ExerciseRoom": "living",
    "Bedroom": "bedroom",
    "Kitchen": "kitchen",
    "Dining": "dining",
    "Bath": "bath", "Sauna": "bath",
    "Entry": "entry", "DraughtLobby": "entry", "Hall": "entry",
    "Closet": "closet", "DressingRoom": "closet", "Alcove": "closet",
    "Storage": "storage", "Attic": "storage", "Basement": "storage",
    "Utility": "utility", "TechnicalRoom": "utility", "Garbage": "utility",
    "Garage": "garage",
}  # everything else (Undefined, UserDefined, Room, Elevated, ...) -> "other"

MAX_ROOMS = 32
MAX_CORNERS = 16
MIN_ROOM_M2 = 0.25
MAX_OVERLAP_M2 = 2.0
MAX_GAP_M2 = 2.0
ORTHO_GRID_CM = 5.0     # raster step used to make an angled room right-angled
MIN_STEP_CM = 20.0      # steps shorter than this are removed from right-angled outlines
AXIS_TOL_DEG = 1.0


def group_of(raw_type: str) -> int:
    return GROUPS.index(TYPE_TO_GROUP.get(raw_type, "other"))


# ----------------------------------------------------------------------------------------- geometry
def _dedupe(pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    keep = [p for i, p in enumerate(pts) if i == 0 or np.abs(p - pts[i - 1]).max() > tol]
    if len(keep) > 1 and np.abs(keep[0] - keep[-1]).max() <= tol:
        keep.pop()
    return np.array(keep)


def _drop_collinear(pts: np.ndarray, tol: float = 0.5) -> np.ndarray:
    pts = list(pts)
    changed = True
    while changed and len(pts) > 4:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            if abs((c - a)[0] * (b - a)[1] - (c - a)[1] * (b - a)[0]) / max(np.linalg.norm(c - a), 1e-9) < tol:
                pts.pop(i)
                changed = True
                break
    return np.array(pts)


def is_orthogonal(pts: np.ndarray) -> bool:
    d = np.roll(pts, -1, axis=0) - pts
    ang = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
    return bool((np.minimum(ang, 90 - ang) <= AXIS_TOL_DEG).all())


def snap_axis(pts: np.ndarray) -> np.ndarray:
    """Make nearly axis-aligned edges exactly axis-aligned (vertex i takes x or y from its neighbour)."""
    pts = pts.copy()
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        d = pts[j] - pts[i]
        if abs(d[0]) < abs(d[1]):
            pts[j, 0] = pts[i, 0]
        else:
            pts[j, 1] = pts[i, 1]
    return pts


def remove_short_steps(pts: np.ndarray, min_step: float) -> np.ndarray:
    """Collapse edges shorter than min_step in a right-angled polygon (keeps it right-angled)."""
    pts = [p.astype(float) for p in pts]
    while len(pts) > 4:
        n = len(pts)
        lengths = [np.abs(pts[(i + 1) % n] - pts[i]).sum() for i in range(n)]
        i = int(np.argmin(lengths))
        if lengths[i] >= min_step:
            break
        a, b = pts[i], pts[(i + 1) % n]
        prev, nxt = pts[i - 1], pts[(i + 2) % n]
        # replace a and b by one corner joining the previous and next edges
        horizontal = abs(b[0] - a[0]) >= abs(b[1] - a[1])
        corner = np.array([prev[0], nxt[1]]) if horizontal else np.array([nxt[0], prev[1]])
        idx = sorted([i, (i + 1) % n], reverse=True)
        for k in idx:
            pts.pop(k)
        pts.insert(min(idx), corner)
        pts = list(_drop_collinear(_dedupe(np.array(pts))))
    return np.array(pts)


def orthogonalize(poly: np.ndarray) -> np.ndarray:
    """Right-angled approximation of an angled room: rasterize at 5 cm, trace, remove small steps."""
    lo = poly.min(0) - 2 * ORTHO_GRID_CM
    px = np.round((poly - lo) / ORTHO_GRID_CM * 16).astype(np.int32)
    size = (np.ceil((poly.max(0) - lo) / ORTHO_GRID_CM).astype(int) + 4)
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [px], 1, cv2.LINE_8, 4)
    up = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)  # trace pixel edges, not centres
    contours, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float) / 2
    out = snap_axis(_drop_collinear(_dedupe(c * ORTHO_GRID_CM + lo)))
    return remove_short_steps(out, MIN_STEP_CM)


def clean_room(poly: np.ndarray) -> np.ndarray:
    pts = _drop_collinear(_dedupe(poly))
    if not is_orthogonal(pts):
        return orthogonalize(pts)
    return remove_short_steps(_drop_collinear(_dedupe(snap_axis(pts))), MIN_STEP_CM)


def gap_m2(room_polys: list[Polygon], walls: list[np.ndarray]) -> float:
    """Area inside the outer boundary covered by neither a room nor a wall."""
    shapes = [p for p in room_polys] + [Polygon(w).buffer(0) for w in walls if len(w) >= 3]
    covered = unary_union(shapes)
    geoms = covered.geoms if isinstance(covered, MultiPolygon) else [covered]
    filled = unary_union([Polygon(g.exterior) for g in geoms])
    return float(filled.difference(covered).area / 1e4)


# ----------------------------------------------------------------------------------------- one floor
def convert_floor(floor) -> tuple[dict | None, str]:
    rooms = []
    for r in floor.rooms:
        pts = clean_room(r.polygon)
        poly = Polygon(pts).buffer(0)
        if not poly.is_valid or poly.is_empty or not isinstance(poly, Polygon):
            return None, "invalid room polygon"
        rooms.append((r.type, poly))
    if len(rooms) > MAX_ROOMS:
        return None, f"more than {MAX_ROOMS} rooms"

    # clip overlaps: the smaller room keeps the shared part
    order = sorted(range(len(rooms)), key=lambda i: rooms[i][1].area)
    taken, clipped, overlap = None, {}, 0.0
    for i in order:
        p = rooms[i][1]
        if taken is not None:
            inter = p.intersection(taken).area
            overlap += inter
            if inter > 0:
                p = p.difference(taken)
        if isinstance(p, MultiPolygon):
            parts = sorted(p.geoms, key=lambda g: -g.area)
            if parts[1].area / 1e4 >= MIN_ROOM_M2:
                return None, "room split in two by an overlap"
            p = parts[0]
        if p.is_empty or p.area / 1e4 < MIN_ROOM_M2:
            return None, "room vanished after clipping"
        clipped[i] = p
        taken = p if taken is None else unary_union([taken, p])
    if overlap / 1e4 > MAX_OVERLAP_M2:
        return None, f"overlap {overlap / 1e4:.1f} m2 > {MAX_OVERLAP_M2}"
    polys = [clipped[i] for i in range(len(rooms))]
    gap = gap_m2(polys, list(floor.walls))
    if gap > MAX_GAP_M2:
        return None, f"gap {gap:.1f} m2 > {MAX_GAP_M2}"

    out_rooms, all_pts = [], []
    for (raw_type, _), p in zip(rooms, polys):
        pts = _drop_collinear(_dedupe(np.array(p.exterior.coords)[:-1]))
        if not is_orthogonal(pts):
            pts = remove_short_steps(snap_axis(pts), MIN_STEP_CM)
        if len(pts) > MAX_CORNERS:
            return None, f"room with more than {MAX_CORNERS} corners"
        out_rooms.append((raw_type, pts))
        all_pts.append(pts)
    allp = np.concatenate(all_pts)
    center = (allp.min(0) + allp.max(0)) / 2
    rooms_json, area = [], 0.0
    for raw_type, pts in out_rooms:
        poly = Polygon(pts)
        if not poly.is_valid:
            return None, "invalid polygon after cleaning"
        if not poly.exterior.is_ccw:  # one winding for every room
            pts = pts[::-1]
        a = poly.area / 1e4
        area += a
        rooms_json.append({"type": raw_type, "group": group_of(raw_type),
                           "corners": np.round((pts - center) / 100, 3).tolist(), "area_m2": round(a, 4)})
    return {"area_m2": round(area, 4), "overlap_m2": round(overlap / 1e4, 3), "gap_m2": round(gap, 3),
            "rooms": rooms_json}, ""


# ----------------------------------------------------------------------------------------- build
def build(out: Path = OUT, limit: int | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with V1_INDEX.open() as f:
        index = list(csv.DictReader(f))
    by_plan = defaultdict(list)
    for r in index:
        by_plan[r["plan"]].append(r)
    plans = list(by_plan.items())[:limit] if limit else list(by_plan.items())
    kept, skipped, reasons, area_err = 0, [], Counter(), []
    t0 = time.monotonic()
    with (out / "floors.jsonl").open("w") as fj:
        for plan, rows in plans:
            floors = {f.name: f for f in parse_svg(RAW / plan / "model.svg")}
            for r in rows:
                rec, why = convert_floor(floors[r["floor"]])
                if rec is None:
                    reason = why.split(" ")[0] if why.startswith(("overlap", "gap")) else why
                    reasons[(r["split"], reason)] += 1
                    skipped.append({"split": r["split"], "plan": plan, "floor": r["floor"], "reason": why})
                    continue
                area_err.append(abs(rec["area_m2"] - float(r["area_m2"])) / float(r["area_m2"]))
                fj.write(json.dumps({"split": r["split"], "plan": plan, "floor": r["floor"],
                                     "v1_area_m2": float(r["area_m2"]), "v1_room_count": int(r["room_count"]),
                                     **rec}) + "\n")
                kept += 1
    with (out / "skipped.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "plan", "floor", "reason"])
        w.writeheader()
        w.writerows(skipped)
    ae = np.array(area_err)
    meta = {
        "groups": GROUPS, "max_rooms": MAX_ROOMS, "max_corners": MAX_CORNERS,
        "rules": {"max_overlap_m2": MAX_OVERLAP_M2, "max_gap_m2": MAX_GAP_M2, "min_room_m2": MIN_ROOM_M2,
                  "min_step_cm": MIN_STEP_CM, "ortho_grid_cm": ORTHO_GRID_CM},
        "floors_in": sum(len(r) for _, r in plans), "floors_kept": kept,
        "kept_by_split": dict(Counter(json.loads(l)["split"] for l in (out / "floors.jsonl").open())),
        "skipped_by_split_reason": {f"{s}: {r}": n for (s, r), n in sorted(reasons.items())},
        "area_change_vs_v1": {"median_pct": round(100 * float(np.median(ae)), 3),
                              "p95_pct": round(100 * float(np.percentile(ae, 95)), 3),
                              "within_2pct": round(100 * float((ae <= 0.02).mean()), 2)},
        "seconds": round(time.monotonic() - t0),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=None, help="only the first N plans (for a quick test)")
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.limit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
