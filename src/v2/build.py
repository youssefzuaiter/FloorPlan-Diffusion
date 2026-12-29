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

import math

import numpy as np
import shapely
from shapely import set_precision
from shapely.affinity import scale as sh_scale, translate
from shapely.geometry import LineString, Polygon, box
from shapely.ops import linemerge, unary_union

from src.v2.data import GROUPS
from src.v2.routes import HALL_MOST, HALL_ROOMS, HALL_SHARE, OPEN_ROUTE, OWN_ENTRANCE, P_LINK, USUAL, components, front_door, hall_share, name_rooms, neighbours, odd_sizes, off_hall

WALL_IN, WALL_OUT = 0.12, 0.25
DOOR, ENTRANCE, DOOR_MARGIN = 0.80, 0.90, 0.05
WINDOW_PER_M2, WINDOW_MIN, WINDOW_MAX, WINDOW_GAP = 0.15, 0.60, 2.20, 0.20
WINDOW_ROOMS = {"living", "bedroom", "kitchen", "dining"}
WINDOW_OTHER_M2 = 7.0  # untyped rooms from this size are treated as living space
NEEDS_WINDOW = {"living", "bedroom"}
CLEAR = 0.60           # free ground needed in front of the entrance
SNAP = 0.40            # facing edges up to this far apart become one wall
ALIGN = 0.20           # outside edges of touching rooms this close are made flush
FRAME = 0.60           # outside edges up to this far from a given outline are moved onto it
MIN_OVERLAP = 0.20     # edges must run side by side for at least this long
MIN_ROOM_M2 = 0.25
GRID = 0.001           # coordinates are kept on a 1 mm grid so shared walls coincide exactly
AREA_TOL = 0.02
WALK = 0.70  # metres: clear path from the entrance to every room in NEEDS_PATH (98 % of real homes have it)
NEEDS_PATH = OPEN_ROUTE | {"bath"}
GATE, GATE_CLEAR = 2.40, 3.0  # a garage door, and the free ground a car needs in front of it
PARKED = (1.80, 4.80, 0.60)   # a car with the space behind it, and the space to get out on one side
WIDE_OPENING = (1.50, 2.40)   # a kitchen without a window gets an opening this wide to a living or dining room that has one
OPEN_PAIRS_MIN_P = 0.65  # living, dining, kitchen and entry also get a second link when real homes usually have one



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
def snap_rooms(polys: list[Polygon], frame: Polygon | None = None, keep=()) -> list[Polygon]:
    """Rooms -> cells that meet exactly. With a `frame`, the cells also fill it exactly. The rooms in `keep` are cells
    already, and their walls stay where they are."""
    pts = []
    for p in polys:
        q = np.array(p.exterior.simplify(GRID).coords)[:-1]
        pts.append(q if p.exterior.is_ccw else q[::-1])
    F = len(pts)  # the frame counts as one more "room" whose edges never move
    if frame is not None:
        q = np.array(frame.exterior.coords)[:-1]
        E = _edges(pts + [q if frame.exterior.is_ccw else q[::-1]])
    else:
        E = _edges(pts)
    fixed = lambda g: [k for k in g if E[k]["r"] == F or E[k]["r"] in keep]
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
            if b["r"] == F:
                if a["side"] == b["side"] and gap <= FRAME and along >= MIN_OVERLAP:
                    pairs.append((gap - FRAME, i, j))  # the outline comes first
                continue
            if a["side"] != b["side"] and gap <= SNAP and along >= MIN_OVERLAP:
                pairs.append((gap, i, j))
            elif a["side"] == b["side"] and gap <= ALIGN and along >= -SNAP:
                pairs.append((gap + SNAP, i, j))  # shared walls first, then flush outsides
    for _, i, j in sorted(pairs):
        a, b = find(i), find(j)
        if a == b:
            continue
        g = groups[a] + groups[b]
        on = fixed(g)
        if len({round(E[k]["pos"], 3) for k in on}) > 1 or max(E[k]["pos"] for k in g) - min(E[k]["pos"] for k in g) > (FRAME if any(E[k]["r"] == F for k in on) else SNAP):
            continue
        sides = {}
        if any(sides.setdefault(E[k]["r"], E[k]["side"]) != E[k]["side"] for k in g):
            continue  # would squash a room flat
        parent[b] = a
        groups[a] = g
        del groups[b]
    for g in groups.values():
        w = np.array([max(E[k]["hi"] - E[k]["lo"], 0.05) for k in g])
        pos = E[fixed(g)[0]]["pos"] if fixed(g) else float(np.average([E[k]["pos"] for k in g], weights=w))
        for k in g:
            E[k]["new"] = pos
    cells = [_largest(set_precision(Polygon(_corners(p, [e for e in E if e["r"] == r])).buffer(0), GRID))
             for r, p in enumerate(pts)]
    if frame is not None:
        cells = [None if c is None else _largest(set_precision(c.intersection(frame), GRID)) for c in cells]

    # smaller rooms keep shared parts, then slivers and holes go to the room they touch most
    order = sorted((i for i, c in enumerate(cells) if c is not None), key=lambda i: (i not in keep, cells[i].area))
    taken = None
    for i in order:
        if taken is not None:
            cells[i] = _largest(set_precision(cells[i].difference(taken), GRID))
        if cells[i] is not None:
            taken = cells[i] if taken is None else unary_union([taken, cells[i]])
    if taken is None:
        return cells
    closed = taken.buffer(SNAP / 2, join_style="mitre").buffer(-SNAP / 2, join_style="mitre")
    filled = frame if frame is not None else unary_union([Polygon(g.exterior) for g in getattr(closed, "geoms", [closed])])
    rest = set_precision(filled.difference(taken), GRID)
    for piece in sorted((g for g in getattr(rest, "geoms", [rest]) if isinstance(g, Polygon) and g.area > 1e-5),
                        key=lambda g: -g.area):
        touch = [(piece.boundary.intersection(c.boundary).length if c is not None else 0.0, i) for i, c in enumerate(cells)]
        for length, i in sorted(touch, key=lambda x: (x[1] not in keep, *x), reverse=True):  # to a room in `keep` only when no other touches
            if length < 0.02:
                continue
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
    if shapely.is_empty(line):
        return out
    for g in shapely.get_parts(line):
        if shapely.get_type_id(g) == 1 and shapely.length(g) > 0:  # 1: a line
            t = (shapely.get_coordinates(g) - a) @ d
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
                line = shapely.linestrings(np.array((p + n * sign * offset, q + n * sign * offset)))
                ok = _spans(shapely.intersection(line, region) if inside else shapely.difference(line, region), p, d)
                use = [(max(x[0], y[0]), min(x[1], y[1])) for x in use for y in ok if min(x[1], y[1]) > max(x[0], y[0])]
                if not use:
                    break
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


def possible_openings(cells: list[Polygon | None], rooms: list[Polygon | None], outer) -> dict:
    """Every place where a door, the front door or a window could go, whatever the rooms are called.

    Judged on the finished rooms, not the cells: a thin part of a cell can vanish inside the walls."""
    ids = [i for i, c in enumerate(cells) if c is not None and rooms[i] is not None]
    half, step = WALL_IN / 2, 0.01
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
    outside, facade = {}, {}
    for i in ids:
        facade[i] = (_segments(cells[i].boundary.intersection(edge)),
                     [(-half - step, rooms[i], True)] + [(face + t, outer, False) for t in (step, CLEAR / 2, CLEAR)])
        o = _opening(facade[i][0], ENTRANCE, facade[i][1], [(-half, rooms[i])])
        if o:
            outside[i] = o
    return {"ids": ids, "walls": walls, "outside": outside, "facade": facade, "outer": outer}


def _garage_door(segs, room: Polygon, outer, taken, doors: list) -> Polygon | None:
    """A garage door on an outside wall, where a car can drive straight in: free ground in front, no other door in its way inside."""
    half, face, step = WALL_IN / 2, WALL_OUT - WALL_IN / 2, 0.01
    ground = [(face + t, outer, False) for t in (step, *np.arange(CLEAR, GATE_CLEAR + step, CLEAR))]
    free, best = room.difference(unary_union([d.buffer(2 * DOOR_MARGIN + CLEAR, join_style="mitre") for d in doors])), None
    wide, deep, out = PARKED
    for s in _free_spans(segs, [(-half - step, room, True), *ground, (0.0, taken, False)]):
        slack = s["span"] - GATE - 2 * DOOR_MARGIN
        for shift in (*np.arange(0, slack, 0.2), slack) if slack > -1e-6 else ():
            o = s | {"at": s["start"] + s["d"] * (DOOR_MARGIN + max(shift, 0.0))}
            floor = lambda a, b: Polygon([o["at"] + o["d"] * t - o["n"] * m for t, m in ((a, half), (b, half), (b, half + deep), (a, half + deep))])
            a, b = (GATE - wide) / 2, (GATE + wide) / 2
            share = lambda p: round(p.intersection(free).area / p.area, 2)
            key = share(floor(a, b)), max(share(floor(a - out, a)), share(floor(b, b + out)))
            if best is None or key > best[0]:
                best = key, o
    return _door_box(best[1], GATE, half, face) if best else None


def _wide_opening(i: int, cells, rooms, bright: list[int]) -> tuple[int, Polygon] | None:
    """(room, opening): the widest place where kitchen i can be open to one of the `bright` rooms."""
    half, best = WALL_IN / 2, None
    for j in bright:
        if cells[i].distance(cells[j]) < GRID:
            for s in _free_spans(_segments(cells[i].boundary.intersection(cells[j].boundary)), [(half + 0.01, rooms[i], True), (-half - 0.01, rooms[j], True)]):
                width = round(min(s["span"] - 2 * DOOR_MARGIN, WIDE_OPENING[1]), 3)
                if width >= WIDE_OPENING[0] and (best is None or width > best[0]):
                    best = width, j, _door_box(s | {"at": s["start"] + s["d"] * DOOR_MARGIN}, width, half, half)
    return best[1:] if best else None


def place_doors(cells: list[Polygon | None], rooms: list[Polygon | None], where: dict, groups: list[int]) -> dict:
    """Choose the doors, entrances, garage doors ("gates") and windows from `possible_openings`, given what every room is.
    A door with "open" is a wide opening without a door leaf, between a kitchen without a window and a room that has one."""
    ids, walls, outside, facade = where["ids"], where["walls"], where["outside"], where["facade"]
    half, face = WALL_IN / 2, WALL_OUT - WALL_IN / 2
    name = [GROUPS[g] for g in groups]
    nb = neighbours(ids, walls, name)
    comps = sorted(components(ids, walls), key=lambda c: (-len(c), -sum(cells[i].area for i in c)))
    doors, entrances, windows, reached, through_private, off = [], [], [], set(), [], []

    def enter(comp: set[int], main: bool) -> None:
        if (found := front_door(comp, nb, outside, name)) is None:
            return
        root, best, prev, crossing = found
        off_here = off_hall(name, root, prev)
        apart = [i for i in off_here if name[i] in OWN_ENTRANCE and i in outside and i != root and i not in prev.values()]
        prev = {v: u for v, u in prev.items() if v not in apart}  # not through a bedroom: these get their own door from outside
        entrances.append({"room": root, "box": _door_box(outside[root], ENTRANCE, half, face)})
        links = {tuple(sorted(e)) for e in prev.items()}
        for i, j in walls:
            if i in comp and {name[i], name[j]} <= {"living", "dining", "kitchen", "entry"} \
                    and P_LINK[groups[i], groups[j]] >= OPEN_PAIRS_MIN_P:
                links.add((i, j))
        for i, j in sorted(links):
            doors.append({"rooms": (i, j), "box": _door_box(walls[i, j], DOOR, half, half)})
        reached.update(best)
        through_private.extend(i for i in crossing if i not in apart)
        for i in apart:
            entrances.append({"room": i, "box": _door_box(outside[i], ENTRANCE, half, face)})
        if main:
            off.extend(i for i in off_here if i not in apart)

    if comps:
        enter(comps[0], True)
        for comp in comps[1:]:
            if all(name[i] in OWN_ENTRANCE for i in comp):
                enter(comp, False)
    gates = []
    for i in (i for i in ids if name[i] == "garage"):
        own = next((e for e in entrances[1:] if e["room"] == i), None)
        for others in (entrances, [e for e in entrances if e is not own]) if own else (entrances,):  # without space for both, the garage door is enough
            near = [d["box"] for d in doors if i in d["rooms"]] + [e["box"] for e in others if e["room"] == i]
            if gate := _garage_door(facade[i][0], rooms[i], where["outer"], unary_union([e["box"].buffer(WINDOW_GAP) for e in others]), near):
                gates.append({"room": i, "box": gate})
                entrances = others
                break
    taken = unary_union([e["box"].buffer(WINDOW_GAP) for e in entrances + gates])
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
    lit = {w["room"] for w in windows}
    for i in (i for i in ids if name[i] == "kitchen" and i not in lit):
        if found := _wide_opening(i, cells, rooms, [j for j in ids if name[j] in ("living", "dining") and j in lit]):
            pair = tuple(sorted((i, found[0])))
            doors = [d for d in doors if d["rooms"] != pair] + [{"rooms": pair, "box": found[1], "open": True}]
    return {"doors": doors, "entrances": entrances, "gates": gates, "windows": windows, "reached": sorted(reached), "through_private": sorted(through_private),
            "off_hall": off}


def _width(room: Polygon) -> float:
    """Side of the widest square that fits in the room (to about 3 cm)."""
    lo, hi = 0.0, 8.0
    for _ in range(8):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if room.buffer(-mid / 2, join_style="mitre").is_empty else (mid, hi)
    return lo


def tight_rooms(rooms: list[Polygon], doors: list[dict], entrances: list[dict], width: float) -> list[int]:
    """Rooms narrower than `width` metres everywhere, or that a clear path of that width from an entrance does not reach."""
    free = unary_union(list(rooms) + [d["box"].buffer(2 * GRID, join_style="mitre") for d in doors + entrances])
    path = free.buffer(-width / 2, join_style="mitre")
    pieces = [g for g in getattr(path, "geoms", [path]) if not g.is_empty]
    walk = [g for g in pieces if any(g.distance(e["box"]) <= width / 2 + 0.01 for e in entrances)]
    return [i for i, r in enumerate(rooms) if r.buffer(-width / 2, join_style="mitre").is_empty or not any(g.intersects(r) for g in walk)]


# ------------------------------------------------------------------------------------------------ hallway
NECK = 0.5  # a narrower passage inside a room splits it in two
HALL_WIDTH = 1.10  # clear width of a hallway that the builder adds
GIVES = {"living", "kitchen", "dining", "bedroom", "storage", "entry", "utility"}  # rooms that can give up a strip for it


def hall_extensions(cells: list[Polygon], name: list[str], off: list[int], front: bool = False, most: int = 8, keep=()) -> list[list[Polygon]]:
    """New versions of the cells in which a hall reaches one of the rooms in `off`, or an outside wall (`front`: the front
    door does not lead into a hall yet), smallest change first.

    A straight strip, HALL_WIDTH wide, is taken from a room between the hall and that room, along one of its walls. The
    room that gives it stays in one piece and keeps a usual size. The rooms in `keep` don't change."""
    w, touch = HALL_WIDTH + WALL_IN, DOOR + WALL_IN + 2 * DOOR_MARGIN
    halls = [i for i, n in enumerate(name) if n == "entry" and i not in keep]
    outline = unary_union(cells)
    outline = max(getattr(outline, "geoms", [outline]), key=lambda g: g.area)
    found = []
    for r, giver in enumerate(cells):
        targets = [(b, cells[b]) for b in off if b != r and cells[b].distance(giver) < GRID] + ([(-1, outline)] if front else [])
        if name[r] not in GIVES or name[r] == "entry" or r in keep or not targets:
            continue
        for h in halls:
            if cells[h].distance(giver) >= GRID:
                continue
            for axis in (0, 1):
                lines = sorted({round(c[axis], 3) for p in (giver, cells[h], *(t for b, t in targets if b >= 0)) for c in p.exterior.coords})
                lo, hi = giver.bounds[1 - axis], giver.bounds[3 - axis]
                for start in sorted({round(v, 3) for c in lines for v in (c, c - w)}):
                    if start < giver.bounds[axis] - GRID or start + w > giver.bounds[axis + 2] + GRID:
                        continue
                    band = box(start, lo, start + w, hi) if axis == 0 else box(lo, start, hi, start + w)
                    for piece in getattr(band.intersection(giver), "geoms", [band.intersection(giver)]):
                        if piece.geom_type != "Polygon" or piece.area < 0.3:
                            continue
                        found += _trimmed(piece, 1 - axis, giver, cells[h], targets, touch, r, h)
    out, seen = [], set()
    for area, r, h, b, strip in sorted(found, key=lambda f: f[0]):
        if (r, h, b) in seen and len(seen) > 2 or len(out) >= most:
            continue
        rest, hall = set_precision(cells[r].difference(strip), GRID), set_precision(cells[h].union(strip), GRID)
        lo, _, wide = USUAL[name[r]]
        if rest.geom_type != "Polygon" or hall.geom_type != "Polygon" or rest.interiors or hall.interiors \
                or rest.area < max(lo, 0.55 * cells[r].area) or _width(rest) < wide:
            continue
        seen.add((r, h, b))
        out.append([rest if i == r else hall if i == h else c for i, c in enumerate(cells)])
    return out


def _trimmed(piece: Polygon, along: int, giver: Polygon, hall: Polygon, targets, touch: float, r: int, h: int) -> list[tuple]:
    """The shortest part of a strip that still touches the hall and a target room for the width of a door."""
    lo, hi = piece.bounds[along], piece.bounds[along + 2]

    def spans(other: Polygon) -> list[tuple[float, float]]:
        shared = piece.boundary.intersection(other.boundary)
        return [(g.bounds[along], g.bounds[along + 2]) for g in getattr(shared, "geoms", [shared]) if not g.is_empty]

    out = []
    for b, cell in targets:
        ends = {lo, hi}
        for a, z in spans(hall) + spans(cell):
            ends |= {v for v in (a, z, a + touch, z - touch) if lo <= v <= hi}
        ends = sorted(ends)
        best = None
        for x, a in enumerate(ends):
            for z in ends[x + 1:]:
                if z - a < 0.3 or best is not None and z - a >= best[0]:
                    continue
                cut = box(a, piece.bounds[1], z, piece.bounds[3]) if along == 0 else box(piece.bounds[0], a, piece.bounds[2], z)
                strip = piece.intersection(cut)
                if strip.geom_type == "Polygon" and strip.boundary.intersection(hall.boundary).length >= touch \
                        and strip.boundary.intersection(cell.boundary).length >= touch:
                    best = z - a, strip
        if best is not None:
            out.append((best[1].area, r, h, b, best[1]))
    return out


def moved_against(cells: list[Polygon], name: list[str], most: int = 8, keep=()) -> list[list[Polygon]]:
    """New versions of the cells in which a detached storage room, garage or utility room stands against the home, nearest place first.

    Real homes in the data often have such a room apart from the rest, and the model draws them that way too."""
    solid = unary_union(cells)
    parts = sorted(getattr(solid, "geoms", [solid]), key=lambda g: -g.area)
    if len(parts) < 2:
        return []
    home, part, others = parts[0], parts[1], unary_union(parts[:1] + parts[2:])
    ids = [i for i, c in enumerate(cells) if part.distance(c.representative_point()) < GRID]
    if any(name[i] not in OWN_ENTRANCE or i in keep for i in ids):
        return []
    x0, y0, x1, y1 = part.bounds
    contact = max(DOOR + WALL_IN, 0.8 * min(x1 - x0, y1 - y0))  # most of a side, not just a corner
    hx, hy = ({round(c[k], 3) for c in home.exterior.coords} for k in (0, 1))
    side = lambda lines, a, z: {v - w for v in lines for w in (a, z)}  # moves that make an edge of the part flush with a line of the home
    moves = {(dx, dy) for dx in side(hx, x0, x1) for dy in {0.0} | side(hy, y0, y1)} | {(dx, dy) for dy in side(hy, y0, y1) for dx in {0.0} | side(hx, x0, x1)}
    out = []
    for dx, dy in sorted(moves, key=lambda m: (round(abs(m[0]) + abs(m[1]), 6), m)):
        there = set_precision(translate(part, dx, dy), GRID)
        if others.intersection(there).area < 1e-6 and home.boundary.intersection(there.boundary).length >= contact:
            out.append([set_precision(translate(c, dx, dy), GRID) if i in ids else c for i, c in enumerate(cells)])
            if len(out) == most:
                break
    return out


def pinched(room: Polygon) -> bool:
    """Is the room really two parts, joined by a neck narrower than NECK?"""
    parts = room.buffer(-NECK / 2, join_style="mitre")
    return sum(p.area > 0.1 for p in getattr(parts, "geoms", [parts])) > 1


# ------------------------------------------------------------------------------------------------ whole plan
def frame_of(outer: Polygon) -> Polygon | None:
    """The outer outline of a building -> the centre lines of its outside cells, or None when a part is too narrow."""
    d = WALL_OUT - WALL_IN / 2
    f = set_precision(outer.buffer(-d, join_style="mitre").simplify(GRID / 2), GRID)
    if not isinstance(outer.buffer(-WALL_OUT, join_style="mitre"), Polygon):  # the outside walls meet: no way through
        return None
    same = isinstance(f, Polygon) and f.buffer(d, join_style="mitre").symmetric_difference(outer).area < 0.001 * outer.area
    return f if same else None


def build_plan(polys_m: list, groups: list[int], area: float | None, rename: bool = True, outer: Polygon | None = None, keep: dict[int, Polygon] | None = None) -> dict:
    """Room polygons (metres) -> finished plan. `complete` = every rule passed, without the `accepted` part.

    With `rename`, rooms may swap names, and a hall may be extended, to give the home sensible routes. The result's
    `groups` say what every room is in the end; `take[i]` is the room whose name room i got.

    With `outer`, the finished building has exactly this outline. Nothing is scaled then, and `area` is not used.
    `keep` = {room: its cell in an earlier plan}: these rooms keep their name and walls. Nothing is scaled then either."""
    keep = keep or {}
    polys_m = [list(keep[i].exterior.coords)[:-1] if i in keep else p for i, p in enumerate(polys_m)]
    polys = [_largest(Polygon(p).buffer(0)) if len(p) >= 3 else None for p in polys_m]
    if any(p is None for p in polys):
        return {"ok": False, "why": "room missing", "sensible": False, "complete": False}
    frame = None if outer is None else frame_of(outer)
    if outer is not None and frame is None:
        return {"ok": False, "why": "outline too narrow", "sensible": False, "complete": False}
    area = area if outer is None and not keep else None
    fit = lambda c: c if area is None else fit_area(c, area)
    cells = fit(snap_rooms(polys, frame, keep))
    plan = _finish(cells, groups, area, rename, keep)
    names = lambda: [GROUPS[g] for g in plan["groups"]]
    trouble = lambda p: (bool(p["why"]), len(p["off_hall"]) + len(p["awkward"]) + len(p["dark"]) + len(p["tight"]) + len(p["odd"]) + len(p["split"]),
                         p["wide_hall"])
    while rename and outer is None and not plan["why"] and not plan["one_piece"]:
        tries = [_finish(fit(c), plan["groups"], area, True, keep) for c in moved_against(plan["cells"], names(), keep=keep)]
        joined = min((p for p in tries if len(getattr(p["outer"], "geoms", [0])) < len(plan["outer"].geoms)), key=trouble, default=None)
        if joined is None or joined["why"]:
            break
        plan = joined | {"take": [plan["take"][t] for t in joined["take"]], "joined": True}
    while rename and not plan["why"] and plan["off_hall"] and len(cells) >= HALL_ROOMS and "entry" in names():
        tries = [_finish(fit(c), plan["groups"], area, True, keep) for c in
                 hall_extensions(plan["cells"], names(), plan["off_hall"], names()[plan["entrances"][0]["room"]] != "entry", keep=keep)]
        better = min(tries, key=trouble, default=None)
        if better is None or trouble(better) >= trouble(plan):
            break
        plan = better | {"take": [plan["take"][t] for t in better["take"]], "hall_added": True}
    if outer is not None and plan["outer"].symmetric_difference(outer).area > 0.001 * outer.area:
        plan |= {"ok": False, "why": plan["why"] or "outline", "sensible": False, "complete": False}
    return plan


def _finish(cells: list[Polygon | None], groups: list[int], area: float | None, rename: bool = False, keep=()) -> dict:
    """Cells -> walls, doors, windows and every check. `rename` lets rooms swap names first (`name_rooms`), but not those in `keep`."""
    rooms = _inside(cells)
    solid = unary_union([c for c in cells if c is not None])
    outer = solid.buffer(WALL_OUT - WALL_IN / 2, join_style="mitre")
    outer = unary_union([Polygon(g.exterior) for g in getattr(outer, "geoms", [outer])])
    where = possible_openings(cells, rooms, outer)
    take = list(range(len(rooms)))
    if rename and all(r is not None for r in rooms):
        lit = {i for i in where["ids"] if any(x["span"] >= WINDOW_MIN + 2 * WINDOW_GAP for x in _free_spans(*where["facade"][i]))}
        take = name_rooms([GROUPS[g] for g in groups], list(where["walls"]), where["outside"], lit, [r.area for r in rooms], [_width(r) for r in rooms], keep)
    groups = [groups[t] for t in take]
    d = place_doors(cells, rooms, where, groups)
    whole, kind, size = all(x is not None for x in rooms), [GROUPS[g] for g in groups], [0.0 if x is None else x.area for x in rooms]
    odd = odd_sizes(kind, size, [_width(x) for x in rooms], HALL_MOST) if whole else []
    halls = hall_share(kind, size) if whole else 0.0
    openings = [x["box"] for x in d["doors"] + d["entrances"] + d["gates"]]
    walls = outer.difference(unary_union([r for r in rooms if r is not None] + openings))
    inside = sum(r.area for r in rooms if r is not None)
    lost = [i for i, r in enumerate(rooms) if r is None or r.area < MIN_ROOM_M2]
    missing = [i for i in range(len(rooms)) if i not in d["reached"]]
    split = [i for i, r in enumerate(rooms) if r is not None and pinched(r)]
    why = ("room lost" if lost else "area" if area is not None and abs(inside - area) / area > AREA_TOL else
           "no entrance" if not d["entrances"] else "room not reachable" if missing else "")
    awkward = [i for i in d["through_private"] if GROUPS[groups[i]] in OPEN_ROUTE]
    lit = {w["room"] for w in d["windows"]}
    dark = [i for i, g in enumerate(groups) if GROUPS[g] in NEEDS_WINDOW and i not in lit]
    tight = [] if why else [i for i in tight_rooms(rooms, d["doors"], d["entrances"], WALK) if GROUPS[groups[i]] in NEEDS_PATH]
    return {"ok": not why, "why": why, "tight": tight, "sensible": not why and not awkward, "awkward": awkward, "windows": d["windows"],
            "dark": dark, "complete": not why and not awkward and not dark and not tight and not d["off_hall"]
            and not odd and not split and outer.geom_type == "Polygon", "odd": odd, "halls": halls, "wide_hall": halls > HALL_SHARE, "split": split, "one_piece": outer.geom_type == "Polygon",
            "groups": groups, "take": take, "cells": cells, "rooms": rooms, "walls": walls, "outer": outer, "doors": d["doors"],
            "entrances": d["entrances"], "gates": d["gates"], "through_private": d["through_private"], "off_hall": d["off_hall"], "unreached": missing,
            "area_m2": inside, "narrow": [i for i, r in enumerate(rooms) if r is not None and r.buffer(-0.45).is_empty]}
