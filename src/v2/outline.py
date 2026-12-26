"""Building outlines: taken from training homes, and read from an uploaded CAD drawing.

Two lines matter. The *outer* outline is what people draw: the outside face of the building. The *inner* outline is the
inside face of the outside walls, WALL_OUT further in. The model is trained on inner outlines, because the training homes
are stored as room shapes. All lengths in metres."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from shapely import set_precision
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from src.v2.build import WALL_OUT
from src.v2.data import remove_short_steps

MAX_OUTLINE = 32       # corners given to the model
STEP = 0.30            # smaller steps in the outline of a training home are uneven walls, not the building's shape
JOIN = 0.05            # loose line ends up to this far apart are joined
GAPS = (0, 0.95, 1.3)  # door openings in the outside walls: the smallest of these that closes the building is used
BRIDGE = 0.40          # spaces up to this width between rooms count as walls
HALF_CANVAS = 12.4     # the model draws within 12.8 m of the centre
AREA_RANGE = (15.0, 400.0)
UNIT_M = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}  # $INSUNITS: inches, feet, mm, cm, m


class OutlineError(ValueError):
    """The drawing can't be used. The message is written for the person who uploaded it."""


def ring(p: Polygon) -> np.ndarray:
    q = np.array(p.exterior.coords)[:-1]
    return q if p.exterior.is_ccw else q[::-1]


def outline_of(rooms: list) -> list[list[float]] | None:
    """Inner outline of a home, counter-clockwise, or None when it is in several blocks or has too many corners."""
    solid = unary_union([Polygon(r).buffer(BRIDGE / 2, join_style="mitre") for r in rooms]).buffer(-BRIDGE / 2, join_style="mitre")
    if not isinstance(solid, Polygon):
        return None
    pts = remove_short_steps(ring(Polygon(solid.exterior).simplify(0.001)) * 100, STEP * 100) / 100
    if not 4 <= len(pts) <= MAX_OUTLINE:
        return None
    p = Polygon(pts)
    return np.round(ring(p), 3).tolist() if p.is_valid and p.symmetric_difference(Polygon(solid.exterior)).area < 0.05 * p.area else None


# ------------------------------------------------------------------------------------------------ uploaded drawings
def _lines(space) -> dict[str, list[np.ndarray]]:
    """Lines per layer. Curves become short straight pieces, so they are refused later."""
    from ezdxf import path

    kinds = ("LINE", "LWPOLYLINE", "POLYLINE", "ARC", "SPLINE", "CIRCLE", "ELLIPSE")
    out: dict[str, list[np.ndarray]] = {}
    for e in space:
        for v in e.virtual_entities() if e.dxftype() == "INSERT" else [e]:
            if v.dxftype() not in kinds:
                continue
            shape = path.make_path(v)
            pts = np.array([(q.x, q.y) for q in (shape.flattening(1e9, segments=8) if shape.has_curves else shape.control_vertices())])
            if len(pts) > 1 and np.ptp(pts, axis=0).max() > 0:
                out.setdefault(e.dxf.layer.upper(), []).append(pts)
    return out


def _block(lines: list[np.ndarray]) -> Polygon | None:
    """The building: the largest shape the lines close, with door openings and gaps in the outside walls closed too."""
    ends = np.array([c for ln in lines for c in (ln[0], ln[-1])])
    ties = [LineString([ends[i], ends[j]]) for i in range(len(ends)) for j in np.flatnonzero(np.abs(ends[i + 1:] - ends[i]).max(axis=1) <= JOIN) + i + 1
            if (ends[i] != ends[j]).any()]
    solid = unary_union(list(polygonize(unary_union([LineString(ln) for ln in lines] + ties))))
    found = []
    for gap in GAPS:  # close no more than needed, so that real notches in the building stay
        closed = solid.buffer(gap / 2, join_style="mitre").buffer(-gap / 2, join_style="mitre") if gap else solid
        parts = [Polygon(p.exterior) for p in getattr(closed, "geoms", [closed]) if isinstance(p, Polygon) and not p.is_empty]
        found.append(max(parts, key=lambda p: p.area, default=Polygon()))
    best = next(p for p in found if p.area >= 0.9 * found[-1].area)
    return None if best.is_empty else best


def _straight(p: Polygon) -> tuple[Polygon, float]:
    """Turn the drawing so its walls run left-right and up-down. Returns the shape and the angle it was turned by."""
    e = np.diff(np.array(p.exterior.coords), axis=0)
    length, angle = np.hypot(e[:, 0], e[:, 1]), np.arctan2(e[:, 1], e[:, 0])
    turn = math.degrees(np.angle(np.sum(length * np.exp(4j * angle))) / 4)
    if abs(turn) > 0.05:
        p = rotate(p, -turn, origin=(0, 0))
    else:
        turn = 0.0
    q = ring(p.simplify(0.01))
    d = np.abs(np.roll(q, -1, axis=0) - q)
    if (d.min(axis=1) > 0.02 + 0.02 * d.max(axis=1)).any():
        raise OutlineError("This outline has slanted or curved walls. The model only draws right angles.")
    flat = d[:, 1] <= d[:, 0]  # edge k runs left-right
    for k in range(len(q)):
        j, ax = (k + 1) % len(q), 1 if flat[k] else 0
        q[k, ax] = q[j, ax] = (q[k, ax] + q[j, ax]) / 2
    return Polygon(q).buffer(0), turn


def check_outline(p: Polygon, hint: str = "") -> Polygon:
    """A right-angled outer outline -> the same shape around (0, 0) on a 1 mm grid, or an OutlineError that says why not."""
    if not isinstance(p, Polygon) or not p.is_valid or p.area == 0:
        raise OutlineError("The outline crosses itself.")
    x0, y0, x1, y1 = p.bounds
    p = set_precision(translate(p, -(x0 + x1) / 2, -(y0 + y1) / 2).simplify(0.001), 0.001)
    if not AREA_RANGE[0] <= p.area <= AREA_RANGE[1]:
        raise OutlineError(f"The building is {p.area:,.0f} m². It has to be between {AREA_RANGE[0]:.0f} and {AREA_RANGE[1]:.0f} m².{hint}")
    if max(x1 - x0, y1 - y0) > 2 * HALF_CANVAS:
        raise OutlineError(f"The building is {max(x1 - x0, y1 - y0):.1f} m long. The longest side can be {2 * HALF_CANVAS:.1f} m.")
    if len(p.exterior.coords) - 1 > MAX_OUTLINE:
        raise OutlineError(f"The outline has {len(p.exterior.coords) - 1} corners. It can have {MAX_OUTLINE} at most.")
    if not isinstance(p.buffer(-WALL_OUT, join_style="mitre"), Polygon):
        raise OutlineError(f"Part of the building is too narrow: the two outside walls alone are {200 * WALL_OUT:.0f} cm thick. Make the narrowest part wider.")
    return p


def drawn_outline(corners) -> Polygon:
    """The outer outline from corners clicked on the page."""
    try:
        q = np.array(corners, dtype=float)
    except (TypeError, ValueError):
        q = np.zeros(0)
    if q.ndim != 2 or q.shape[1] != 2 or not 4 <= len(q) <= MAX_OUTLINE or not np.isfinite(q).all():
        raise OutlineError("Draw the building as one closed line with at least 4 corners.")
    p = Polygon(q)
    if not p.is_valid:
        raise OutlineError("The outline crosses itself.")
    return check_outline(_straight(p)[0])


def read_outline(file: Path) -> tuple[Polygon, list[str]]:
    """The outer outline in a .dxf, in metres around (0, 0), and notes about what was assumed. y runs down, as in every
    plan here (CAD drawings have y up, and src/v2/export.py turns it back).

    Lines on a layer called OUTLINE or BOUNDARY count first, then layers with WALL or WINDOW in their name, then everything."""
    import ezdxf
    from ezdxf import recover

    try:
        doc, _ = recover.readfile(str(file))
    except (OSError, ezdxf.DXFError) as e:
        raise OutlineError("This file can't be read as a CAD drawing (.dxf).") from e
    layers, notes = _lines(doc.modelspace()), []
    unit = UNIT_M.get(doc.header.get("$INSUNITS", 0))
    units = [("", unit)] if unit else [("millimetres", 0.001), ("metres", 1.0), ("centimetres", 0.01)]
    pick = lambda *words: [ln for name, ls in layers.items() if any(w in name for w in words) for ln in ls]
    found = []
    for lines in (pick("OUTLINE", "BOUNDARY"), pick("WALL", "WINDOW"), pick("")):
        found = [(name, p) for name, u in units if lines and (p := _block([ln * u for ln in lines])) is not None]
        if found:
            break
    if not found:
        raise OutlineError("No closed outline found. Draw the outside of the building as one closed polyline.")
    if unit is None:
        found = [(name, p) for name, p in found if AREA_RANGE[0] <= p.area <= AREA_RANGE[1]]
        if not found:
            raise OutlineError("The drawing doesn't say its units, and no usual unit gives a home-sized building.")
        notes.append(f"The drawing doesn't say its units, so I took {found[0][0]}.")
    shape = found[0][1]
    shape, turn = _straight(shape)
    if turn:
        notes.append(f"The drawing was turned by {-turn:.1f}° so its walls run straight.")
    return check_outline(scale(shape, 1, -1, origin=(0, 0)), " Check the drawing's units."), notes
