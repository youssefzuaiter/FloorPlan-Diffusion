"""v2 finished plans: room shapes -> straight shared walls, doors and an entrance (no neural network).

1. Snap: facing edges of neighbouring rooms move onto one shared line (the wall's centre line), so rooms become cells
   that meet exactly; leftover overlaps are clipped and leftover slivers and holes go to the neighbour they touch most.
2. Walls: every cell is shrunk by half an inside wall; the outline grows by an outside wall. Wall thickness never
   scales: only the cells are scaled, until the rooms' inside area equals the requested area (plan C6).
3. Doors: a tree of doors from the entrance reaches every room. Which neighbours get a door follows real training
   homes (door_stats.json); going through bedrooms, baths and storage is avoided where another way exists.
4. Windows: living rooms, bedrooms, kitchens, dining rooms and larger untyped rooms get windows on outside walls, about
   0.15 m of window per m2 of floor, as in real training homes (98 % of real living rooms and bedrooms have one).

All lengths in metres. Typical real values (training floors): inside wall 0.11 m, door opening 0.77 m.
"""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

import numpy as np
from shapely import set_precision
from shapely.affinity import scale as sh_scale
from shapely.geometry import LineString, Polygon, box
from shapely.ops import linemerge, unary_union

from src.v2.data import GROUPS

WALL_IN, WALL_OUT = 0.12, 0.25
DOOR, ENTRANCE, DOOR_MARGIN = 0.80, 0.90, 0.05
WINDOW_PER_M2, WINDOW_MIN, WINDOW_MAX, WINDOW_GAP = 0.15, 0.60, 2.20, 0.20
WINDOW_ROOMS = {"living", "bedroom", "kitchen", "dining"}
WINDOW_OTHER_M2 = 7.0  # untyped rooms from this size are treated as living space
NEEDS_WINDOW = {"living", "bedroom"}
CLEAR = 0.60           # free ground needed in front of the entrance
SNAP = 0.40            # facing edges up to this far apart become one wall
ALIGN = 0.20           # outside edges of touching rooms this close are made flush
MIN_OVERLAP = 0.20     # edges must run side by side for at least this long
MIN_ROOM_M2 = 0.25
GRID = 0.001           # coordinates are kept on a 1 mm grid so shared walls coincide exactly
AREA_TOL = 0.02
PRIVATE = {"bedroom", "bath", "closet", "storage", "garage"}
OPEN_ROUTE = {"living", "kitchen", "dining", "entry", "bedroom"}  # sensible: reached without crossing a private room
WALK = 0.70  # metres: clear path from the entrance to every room in NEEDS_PATH (98 % of real homes have it)
NEEDS_PATH = OPEN_ROUTE | {"bath"}
OWN_ENTRANCE = {"garage", "storage", "utility"}
ENTRANCE_ORDER = ("entry", "living", "kitchen", "dining", "utility", "other", "bedroom", "storage", "garage", "closet", "bath")
OPEN_PAIRS_MIN_P = 0.65  # living, dining, kitchen and entry also get a second link when real homes usually have one

_STATS = json.loads((Path(__file__).parent / "door_stats.json").read_text())
P_LINK = np.array(_STATS["p_link"])


# ------------------------------------------------------------------------------------------------ geometry helpers
def _largest(g) -> Polygon | None:
    if g.is_empty:
        return None
    parts = [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon)]
    return max(parts, key=lambda p: p.area) if parts else None


def _segments(line) -> list[tuple[np.ndarray, np.ndarray]]:
    """Straight pieces of a (multi)line, longest first."""
    parts = [p for p in getattr(line, "geoms", [line]) if p.geom_type in ("LineString", "LinearRing") and p.length > 0]
    if not parts:
        return []
    merged = linemerge(parts) if len(parts) > 1 else parts[0]
    out = []
    for p in getattr(merged, "geoms", [merged]):
        c = np.array(p.simplify(GRID / 2).coords)
        out += [(a, b) for a, b in zip(c[:-1], c[1:])]
    return sorted(out, key=lambda s: -np.linalg.norm(s[1] - s[0]))


def _edges(polys: list[np.ndarray]) -> list[dict]:
    """Axis-aligned edges: axis 0 = vertical (x fixed). side = +1 when the room lies at larger x (or y)."""
    out = []
    for r, p in enumerate(polys):
        n = len(p)
        for k in range(n):
            a, b = p[k], p[(k + 1) % n]
            ax = 0 if abs(a[0] - b[0]) <= abs(a[1] - b[1]) else 1
            d = b[1 - ax] - a[1 - ax]
            side = (-1 if d > 0 else 1) if ax == 0 else (1 if d > 0 else -1)  # counter-clockwise rooms
            out.append({"r": r, "k": k, "ax": ax, "pos": (a[ax] + b[ax]) / 2, "lo": min(a[1 - ax], b[1 - ax]),
                        "hi": max(a[1 - ax], b[1 - ax]), "side": side})
    return out


def _corners(p: np.ndarray, edges: list[dict]) -> list[list[float]]:
    """Corners of a room whose edges moved to e["new"]. Two edges in a row along the same axis get a step between them,
    so every wall stays straight."""
    out = []
    for k in range(len(p)):
        before, after = edges[k - 1], edges[k]
        for e in (before, after) if before["ax"] == after["ax"] else (None,):
            q = p[k].copy()
            for x in (before, after) if e is None else (e,):
                q[x["ax"]] = x["new"]
            out.append(q.tolist())
    return out


# ------------------------------------------------------------------------------------------------ 1. shared walls
def snap_rooms(polys: list[Polygon]) -> list[Polygon]:
    pts = []
    for p in polys:
        q = np.array(p.exterior.simplify(GRID).coords)[:-1]
        pts.append(q if p.exterior.is_ccw else q[::-1])
    E = _edges(pts)
    parent = list(range(len(E)))
    groups = {i: [i] for i in range(len(E))}

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    pairs = []
    for i, a in enumerate(E):
        for j in range(i + 1, len(E)):
            b = E[j]
            if a["ax"] != b["ax"] or a["r"] == b["r"]:
                continue
            gap = abs(a["pos"] - b["pos"])
            along = min(a["hi"], b["hi"]) - max(a["lo"], b["lo"])
            if a["side"] != b["side"] and gap <= SNAP and along >= MIN_OVERLAP:
                pairs.append((gap, i, j))
            elif a["side"] == b["side"] and gap <= ALIGN and along >= -SNAP:
                pairs.append((gap + SNAP, i, j))  # shared walls first, then flush outsides
    for _, i, j in sorted(pairs):
        a, b = find(i), find(j)
        if a == b:
            continue
        g = groups[a] + groups[b]
        if max(E[k]["pos"] for k in g) - min(E[k]["pos"] for k in g) > SNAP:
            continue
        sides = {}
        if any(sides.setdefault(E[k]["r"], E[k]["side"]) != E[k]["side"] for k in g):
            continue  # would squash a room flat
        parent[b] = a
        groups[a] = g
        del groups[b]
    for g in groups.values():
        w = np.array([max(E[k]["hi"] - E[k]["lo"], 0.05) for k in g])
        pos = float(np.average([E[k]["pos"] for k in g], weights=w))
        for k in g:
            E[k]["new"] = pos
    cells = [_largest(set_precision(Polygon(_corners(p, [e for e in E if e["r"] == r])).buffer(0), GRID))
             for r, p in enumerate(pts)]

    # smaller rooms keep shared parts, then slivers and holes go to the room they touch most
    order = sorted((i for i, c in enumerate(cells) if c is not None), key=lambda i: cells[i].area)
    taken = None
    for i in order:
        if taken is not None:
            cells[i] = _largest(set_precision(cells[i].difference(taken), GRID))
        if cells[i] is not None:
            taken = cells[i] if taken is None else unary_union([taken, cells[i]])
    if taken is None:
        return cells
    closed = taken.buffer(SNAP / 2, join_style="mitre").buffer(-SNAP / 2, join_style="mitre")
    filled = unary_union([Polygon(g.exterior) for g in getattr(closed, "geoms", [closed])])
    rest = set_precision(filled.difference(taken), GRID)
    for piece in sorted((g for g in getattr(rest, "geoms", [rest]) if isinstance(g, Polygon) and g.area > 1e-5),
                        key=lambda g: -g.area):
        touch = [(piece.boundary.intersection(c.boundary).length if c is not None else 0.0, i) for i, c in enumerate(cells)]
        for length, i in sorted(touch, reverse=True):
            if length < 0.02:
                break
            merged = set_precision(unary_union([cells[i], piece]), GRID)
            if isinstance(merged, Polygon) and not merged.interiors:
                cells[i] = merged
                break
    return cells


# ------------------------------------------------------------------------------------------------ 2. walls
def _inside(cells: list[Polygon | None]) -> list[Polygon | None]:
    return [None if c is None else _largest(c.buffer(-WALL_IN / 2, join_style="mitre")) for c in cells]


def fit_area(cells: list[Polygon | None], area: float) -> list[Polygon | None]:
    """Scale the cells (not the walls) until the rooms' inside area equals the request."""
    for _ in range(12):
        now = sum(p.area for p in _inside(cells) if p is not None)
        if now <= 0 or abs(now - area) / area < 1e-4:
            break
        s = math.sqrt(area / now)
        cells = [None if c is None else sh_scale(c, s, s, origin=(0, 0)) for c in cells]
    return [None if c is None else _largest(set_precision(c, GRID)) for c in cells]


# ------------------------------------------------------------------------------------------------ 3. doors
def _spans(line: LineString, a: np.ndarray, d: np.ndarray) -> list[tuple[float, float]]:
    """Where the straight pieces of `line` lie, in metres along the wall that starts at a and runs in direction d."""
    out = []
    for g in getattr(line, "geoms", [line]):
        if g.geom_type == "LineString" and g.length > 0:
            t = (np.array(g.coords) - a) @ d
            out.append((float(t.min()), float(t.max())))
    return out


def _free_spans(segs, free_on) -> list[dict]:
    """Stretches of the wall segments where an opening can go.

    free_on lists (offset, region, inside): at that distance from the wall's centre line you must be inside (or outside)
    the region along the whole stretch, so an opening never leads into solid wall."""
    out = []
    for p, q in segs:
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([-d[1], d[0]])
        for sign in (1, -1):
            use = [(0.0, float(np.linalg.norm(q - p)))]
            for offset, region, inside in free_on:
                line = LineString([p + n * sign * offset, q + n * sign * offset])
                ok = _spans(line.intersection(region) if inside else line.difference(region), p, d)
                use = [(max(x[0], y[0]), min(x[1], y[1])) for x in use for y in ok if min(x[1], y[1]) > max(x[0], y[0])]
            out += [{"span": hi - lo, "start": p + d * lo, "d": d, "n": n * sign} for lo, hi in use]
    return out


def _opening(segs, width: float, free_on, stand) -> dict | None:
    """The best place for a door of `width`, or None.

    stand lists (offset, room): there should be WALK metres of free floor in front of the door, starting at that distance
    from the wall's centre line. Places with free floor on more sides come first, then the longest stretch of wall, then
    the place nearest a corner (so the open door rests against a wall)."""
    best = None
    for s in _free_spans(segs, free_on):
        slack = s["span"] - width - 2 * DOOR_MARGIN
        if slack < -1e-6:
            continue
        for order, shift in enumerate((0.0, slack, slack / 2) if slack > 0.01 else (0.0,)):
            o = s | {"at": s["start"] + s["d"] * (DOOR_MARGIN + shift)}
            free = 0
            for offset, room in stand:
                far = offset + math.copysign(WALK, offset)
                spot = Polygon([o["at"] + o["d"] * t + o["n"] * m for t, m in ((0, offset), (width, offset), (width, far), (0, far))])
                free += spot.difference(room).area < 0.01
            key = (-free, -round(s["span"], 6), order)
            if best is None or key < best[0]:
                best = (key, o)
    return best[1] if best else None


def _door_box(o: dict, width: float, before: float, after: float) -> Polygon:
    """The opening as a rectangle, reaching `before` and `after` metres to either side of the wall's centre line."""
    c = [o["at"] + o["d"] * t + o["n"] * m for t in (0, width) for m in (-before, after)]
    return box(*np.min(c, 0), *np.max(c, 0))


def place_doors(cells: list[Polygon | None], rooms: list[Polygon | None], outer, groups: list[int]) -> dict:
    """Doors are placed against the finished rooms, not the cells: a thin part of a cell can vanish inside the walls."""
    ids = [i for i, c in enumerate(cells) if c is not None and rooms[i] is not None]
    half, step = WALL_IN / 2, 0.01
    name = [GROUPS[g] for g in groups]
    walls = {}
    for x, i in enumerate(ids):
        for j in ids[x + 1:]:
            if cells[i].distance(cells[j]) < GRID:
                segs = _segments(cells[i].boundary.intersection(cells[j].boundary))
                o = _opening(segs, DOOR, [(half + step, rooms[i], True), (-half - step, rooms[j], True)],
                             [(half, rooms[i]), (-half, rooms[j])])
                if o:
                    walls[i, j] = o
    outline = unary_union([cells[i] for i in ids])
    edge = unary_union([Polygon(g.exterior).boundary for g in getattr(outline, "geoms", [outline])])
    face = WALL_OUT - half
    outside, facade, windows = {}, {}, []
    for i in ids:
        facade[i] = (_segments(cells[i].boundary.intersection(edge)),
                     [(-half - step, rooms[i], True)] + [(face + t, outer, False) for t in (step, CLEAR / 2, CLEAR)])
        o = _opening(facade[i][0], ENTRANCE, facade[i][1], [(-half, rooms[i])])
        if o:
            outside[i] = o

    nb = {i: {} for i in ids}
    for i, j in walls:
        cost = -math.log(P_LINK[groups[i], groups[j]])
        nb[i][j] = nb[j][i] = cost
    comps, seen = [], set()
    for i in ids:
        if i not in seen:
            comp, todo = {i}, [i]
            while todo:
                for v in nb[todo.pop()]:
                    if v not in comp:
                        comp.add(v)
                        todo.append(v)
            seen |= comp
            comps.append(comp)
    comps.sort(key=lambda c: (-len(c), -sum(cells[i].area for i in c)))

    doors, entrances, reached, through_private = [], [], set(), []

    def tree(root: int) -> tuple[dict, dict, list[int]]:
        """Cheapest routes from the entrance; also the rooms whose route crosses a private room (or enters by one)."""
        best, prev, heap = {root: 0.0}, {}, [(0.0, root)]
        while heap:
            c, u = heapq.heappop(heap)
            if c > best[u]:
                continue
            for v, w in nb[u].items():
                total = c + w + (4.0 if name[u] in PRIVATE and u != root else 0.0)
                if total < best.get(v, math.inf):
                    best[v], prev[v] = total, u
                    heapq.heappush(heap, (total, v))
        crossing = []
        for v in prev:
            u, private = prev[v], name[root] in PRIVATE
            while u != root:
                private |= name[u] in PRIVATE
                u = prev[u]
            if private:
                crossing.append(v)
        return best, prev, crossing

    def enter(comp: set[int]) -> bool:
        cand = [i for i in comp if i in outside]
        if not cand:
            return False
        routes = {i: tree(i) for i in cand}
        root = min(cand, key=lambda i: (sum(name[v] in OPEN_ROUTE for v in routes[i][2]), ENTRANCE_ORDER.index(name[i]),
                                        sum(nb[i].values()) / max(len(nb[i]), 1)))
        best, prev, crossing = routes[root]
        entrances.append({"room": root, "box": _door_box(outside[root], ENTRANCE, half, face)})
        links = {tuple(sorted(e)) for e in prev.items()}
        for i, j in walls:
            if i in comp and {name[i], name[j]} <= {"living", "dining", "kitchen", "entry"} \
                    and P_LINK[groups[i], groups[j]] >= OPEN_PAIRS_MIN_P:
                links.add((i, j))
        for i, j in sorted(links):
            doors.append({"rooms": (i, j), "box": _door_box(walls[i, j], DOOR, half, half)})
        reached.update(best)
        through_private.extend(crossing)
        return True

    if comps:
        enter(comps[0])
        for comp in comps[1:]:
            if all(name[i] in OWN_ENTRANCE for i in comp):
                enter(comp)
    taken = unary_union([e["box"].buffer(WINDOW_GAP) for e in entrances])
    for i in ids:
        size = rooms[i].area
        if name[i] not in WINDOW_ROOMS and not (name[i] == "other" and size >= WINDOW_OTHER_M2):
            continue
        need = max(WINDOW_PER_M2 * size, WINDOW_MIN)
        for s in sorted(_free_spans(facade[i][0], facade[i][1] + [(0.0, taken, False)]), key=lambda s: -s["span"]):
            width = min(s["span"] - 2 * WINDOW_GAP, WINDOW_MAX, max(need, WINDOW_MIN))
            if need < WINDOW_MIN / 2 or width < WINDOW_MIN:
                break
            o = s | {"at": s["start"] + s["d"] * (s["span"] - width) / 2}
            windows.append({"room": i, "box": _door_box(o, width, half, face)})
            need -= width
    return {"doors": doors, "entrances": entrances, "windows": windows, "reached": sorted(reached), "through_private": sorted(through_private)}


def tight_rooms(rooms: list[Polygon], doors: list[dict], entrances: list[dict], width: float) -> list[int]:
    """Rooms narrower than `width` metres everywhere, or that a clear path of that width from an entrance does not reach."""
    free = unary_union(list(rooms) + [d["box"].buffer(2 * GRID, join_style="mitre") for d in doors + entrances])
    path = free.buffer(-width / 2, join_style="mitre")
    pieces = [g for g in getattr(path, "geoms", [path]) if not g.is_empty]
    walk = [g for g in pieces if any(g.distance(e["box"]) <= width / 2 + 0.01 for e in entrances)]
    return [i for i, r in enumerate(rooms) if r.buffer(-width / 2, join_style="mitre").is_empty or not any(g.intersects(r) for g in walk)]


# ------------------------------------------------------------------------------------------------ whole plan
def build_plan(polys_m: list, groups: list[int], area: float) -> dict:
    """Room polygons (metres) -> finished plan. `ok` is the registered rule, without the `accepted` part."""
    polys = [_largest(Polygon(p).buffer(0)) if len(p) >= 3 else None for p in polys_m]
    if any(p is None for p in polys):
        return {"ok": False, "why": "room missing", "sensible": False, "complete": False}
    cells = fit_area(snap_rooms(polys), area)
    rooms = _inside(cells)
    solid = unary_union([c for c in cells if c is not None])
    outer = solid.buffer(WALL_OUT - WALL_IN / 2, join_style="mitre")
    outer = unary_union([Polygon(g.exterior) for g in getattr(outer, "geoms", [outer])])
    d = place_doors(cells, rooms, outer, groups)
    openings = [x["box"] for x in d["doors"] + d["entrances"]]
    walls = outer.difference(unary_union([r for r in rooms if r is not None] + openings))
    inside = sum(r.area for r in rooms if r is not None)
    lost = [i for i, r in enumerate(rooms) if r is None or r.area < MIN_ROOM_M2]
    missing = [i for i in range(len(rooms)) if i not in d["reached"]]
    why = ("room lost" if lost else "area" if abs(inside - area) / area > AREA_TOL else
           "no entrance" if not d["entrances"] else "room not reachable" if missing else "")
    awkward = [i for i in d["through_private"] if GROUPS[groups[i]] in OPEN_ROUTE]
    lit = {w["room"] for w in d["windows"]}
    dark = [i for i, g in enumerate(groups) if GROUPS[g] in NEEDS_WINDOW and i not in lit]
    tight = [] if why else [i for i in tight_rooms(rooms, d["doors"], d["entrances"], WALK) if GROUPS[groups[i]] in NEEDS_PATH]
    return {"ok": not why, "why": why, "tight": tight, "sensible": not why and not awkward, "awkward": awkward, "windows": d["windows"],
            "dark": dark, "complete": not why and not awkward and not dark and not tight, "rooms": rooms, "walls": walls, "outer": outer, "doors": d["doors"],
            "entrances": d["entrances"], "through_private": d["through_private"], "unreached": missing,
            "area_m2": inside, "narrow": [i for i, r in enumerate(rooms) if r is not None and r.buffer(-0.45).is_empty]}
