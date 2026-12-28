"""Puts furniture (src/v2/furniture.py) into a finished plan. Rules and a small search, no neural network.

For every room there is a list of pieces it should have, in order of importance. The search keeps the best few layouts and adds
one piece at a time. A layout counts only when
- every piece stands inside the room, and nothing stands in the way of a door or of its swing;
- nothing taller than a window sill stands in front of a window;
- the floor each piece needs in front of it stays free, and
- you can walk (60 cm wide, 90 cm in a hall) from every door of the room to every other door and to every piece.
So `missing` says something about the plan: a bedroom without room for a bed has no bed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from src.v2.data import GROUPS
from src.v2.doors import Doors
from src.v2.draw import TOILET, numbered, room_names
from src.v2.furniture import KINDS, Kind
from src.v2.mesh import SILL_M
from src.v2.routes import small_living

STEP, WALK, HALL_WALK = 0.1, 0.60, 0.90
DOOR_CLEAR = 0.65     # free floor in front of a door, on both sides
WINDOW_CLEAR = 0.35   # nothing tall stands this close in front of a window
BEHIND_CAR = 0.40     # between a car and the garage door
KEEP, TRY = 10, 6     # layouts kept after every piece, places tried for a piece in each of them
FAR = 1e6


@dataclass(frozen=True)
class Item:
    kind: str
    room: int
    x: float   # the middle of the piece's back, in the plan's coordinates
    y: float
    nx: float  # where its front looks
    ny: float

    @property
    def of(self) -> Kind:
        return KINDS[self.kind]

    def at(self, x: float, y: float) -> tuple[float, float]:
        """The piece's own axes -> the plan."""
        return self.x + x * self.ny + y * self.nx, self.y - x * self.nx + y * self.ny

    def rect(self, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
        (a, b), (c, d) = self.at(x0, y0), self.at(x1, y1)
        return min(a, c), min(b, d), max(a, c), max(b, d)

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.rect(-self.of.w / 2, 0, self.of.w / 2, self.of.d)


# ------------------------------------------------------------------------------------------------ many places at once, as arrays
def _rects(p: np.ndarray, n: np.ndarray, r) -> np.ndarray:
    """A rectangle in a piece's own axes, for many places: backs p (k, 2), directions n (k, 2) -> (k, 4)."""
    t = np.stack([n[:, 1], -n[:, 0]], 1)
    a, b = p + t * r[0] + n * r[1], p + t * r[2] + n * r[3]
    return np.concatenate([np.minimum(a, b), np.maximum(a, b)], 1)


def _hits(a: np.ndarray, b: np.ndarray, eps: float = 0.005) -> np.ndarray:
    """Which rectangles of a (..., 4) overlap one of b (m, 4)."""
    if len(b) == 0:
        return np.zeros(a.shape[:-1], bool)
    a = a[..., None, :]
    return ((a[..., 0] < b[:, 2] - eps) & (a[..., 2] > b[:, 0] + eps) & (a[..., 1] < b[:, 3] - eps) & (a[..., 3] > b[:, 1] + eps)).any(-1)


@dataclass
class Places:
    """Possible places for one kind of piece."""
    kind: str
    p: np.ndarray
    n: np.ndarray
    box: np.ndarray    # (k, 4)
    zones: np.ndarray  # (k, 2, 4), unused ones far away
    score: np.ndarray

    def pick(self, keep: np.ndarray, score: np.ndarray | None = None) -> "Places":
        return Places(self.kind, self.p[keep], self.n[keep], self.box[keep], self.zones[keep], (self.score if score is None else score)[keep])


@dataclass
class Layout:
    score: float
    items: tuple
    boxes: np.ndarray
    zones: np.ndarray


class Room:
    def __init__(self, i: int, plan: dict, groups: list[int], names: list[str], swings: list):
        self.i, self.shape, self.kind, self.area = i, plan["rooms"][i], GROUPS[groups[i]], plan["rooms"][i].area
        self.name = re.sub(r" \d+$", "", names[i])
        self.big = self.shape.buffer(0.004, join_style="mitre")
        shapely.prepare(self.big)
        self.doors, keep, self.windows = [], [], []
        for o, hinge, shut, wide in swings:
            if i not in ((o["room"],) if "room" in o else o["rooms"]):
                continue
            x0, y0, x1, y1 = o["box"].bounds
            reach = (0, DOOR_CLEAR) if x1 - x0 > y1 - y0 else (DOOR_CLEAR, 0)
            leaf = Polygon([hinge, shut, shut + wide - hinge, wide])
            for part in (box(x0 - reach[0], y0 - reach[1], x1 + reach[0], y1 + reach[1]), leaf):
                part = part.intersection(self.shape)
                if part.area > 0.02:
                    keep.append(part.bounds)
            self.doors.append(o["box"])
        self.gates = []  # (middle of the opening on the inside, into the room, along the wall)
        for o in [d for d in plan["doors"] if d.get("open") and i in d["rooms"]] + [g for g in plan.get("gates", []) if g["room"] == i]:
            x0, y0, x1, y1 = o["box"].bounds
            clear = DOOR_CLEAR if "rooms" in o else BEHIND_CAR
            reach = (0, clear) if x1 - x0 > y1 - y0 else (clear, 0)
            part = box(x0 - reach[0], y0 - reach[1], x1 + reach[0], y1 + reach[1]).intersection(self.shape)
            if part.area > 0.02:
                keep.append(part.bounds)
            if "rooms" in o:
                self.doors.append(o["box"])
            else:
                n = np.array([0.0, 1.0] if reach[1] else [1.0, 0.0])
                mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
                n = n if part.centroid.x * n[0] + part.centroid.y * n[1] > mid @ n else -n
                self.gates.append((mid + n * min(x1 - x0, y1 - y0) / 2, n, n[::-1]))
        for w in plan["windows"]:
            if w["room"] == i:
                x0, y0, x1, y1 = w["box"].bounds
                reach = (0, WINDOW_CLEAR) if x1 - x0 > y1 - y0 else (WINDOW_CLEAR, 0)
                self.windows.append(box(x0 - reach[0], y0 - reach[1], x1 + reach[0], y1 + reach[1]).intersection(self.shape).bounds)
        self.keep, self.windows = np.array(keep).reshape(-1, 4), np.array(self.windows).reshape(-1, 4)
        self.width = HALL_WALK if self.kind == "entry" else WALK
        self.edges = []
        for ring in (self.shape.exterior, *self.shape.interiors):
            c = np.array(ring.coords)
            for a, b in zip(c[:-1], c[1:]):
                if (long := float(np.linalg.norm(b - a))) > 0.05:
                    t = (b - a) / long
                    n = np.array([-t[1], t[0]])
                    n = n if shapely.contains_xy(self.big, *((a + b) / 2 + 0.02 * n)) else -n
                    self.edges.append((a, t, n, long))
        self.known: dict = {}
        self.walkable = self.can_walk(np.zeros((0, 4)), np.zeros((0, 4)))  # some closets are too narrow for that without any furniture

    def inside(self, r: np.ndarray) -> np.ndarray:
        return shapely.covers(self.big, shapely.box(r[..., 0], r[..., 1], r[..., 2], r[..., 3]))

    def check(self, kind: str, p: np.ndarray, n: np.ndarray, score: np.ndarray, zones: bool = True) -> Places:
        """The places where the piece fits in the empty room, one for every way to use it."""
        k, out = KINDS[kind], []
        body = _rects(p, n, (-k.w / 2, 0, k.w / 2, k.d))
        good = self.inside(body) & ~_hits(body, self.keep)
        seen = _hits(body, self.windows)
        if k.h > SILL_M + 0.1:
            good &= ~seen
        p, n, body, score = p[good], n[good], body[good], score[good] + k.likes.get("window", 0.0) * seen[good]
        if len(p) and len(self.keep) and "far" in k.likes:
            mid, doors = (body[:, None, :2] + body[:, None, 2:]) / 2, (self.keep[None, :, :2] + self.keep[None, :, 2:]) / 2
            score = score + k.likes["far"] * np.minimum(np.linalg.norm(mid - doors, axis=2).min(1), 4.0)
        for lost, need in k.zones if zones else ((0.0, ()),):
            z = np.full((len(p), 2, 4), FAR)
            fits = np.ones(len(p), bool)
            for j, r in enumerate(need):
                z[:, j] = _rects(p, n, r)
                fits &= self.inside(z[:, j])
            out.append(Places(kind, p[fits], n[fits], body[fits], z[fits], score[fits] - lost))
        return Places(kind, *(np.concatenate([getattr(o, a) for o in out]) for a in ("p", "n", "box", "zones", "score")))

    def along_walls(self, kind: str) -> Places:
        if kind not in self.known:
            k, p, n, score = KINDS[kind], [], [], []
            for a, t, m, long in self.edges:
                if long < k.w - 0.005:
                    continue
                s = np.unique(np.concatenate([np.arange(k.w / 2, long - k.w / 2 + 1e-6, STEP), [long / 2, max(long - k.w / 2, k.w / 2)]]).round(4))
                gap = np.minimum(s - k.w / 2, long - k.w / 2 - s)
                p.append(a + s[:, None] * t)
                n.append(np.tile(m, (len(s), 1)))
                score.append(k.likes.get("corner", 0.0) * (gap < 0.02) + k.likes.get("middle", 0.0) * (1 - np.abs(2 * s / long - 1)))
            none = np.zeros((0, 2))
            self.known[kind] = self.check(kind, np.concatenate(p or [none]), np.concatenate(n or [none]), np.concatenate(score or [none[:, 0]]))
        return self.known[kind]

    def standing_free(self, kind: str) -> Places:
        """Places in the middle of the floor, for tables and cars."""
        if (key := kind + " free") not in self.known:
            k, (x0, y0, x1, y1), c = KINDS[kind], self.shape.bounds, self.shape.centroid
            gx, gy = np.meshgrid(np.arange(x0 + 0.3, x1 - 0.2, 0.15), np.arange(y0 + 0.3, y1 - 0.2, 0.15))
            mid = np.stack([gx.ravel(), gy.ravel()], 1)
            p, n = zip(*((mid - np.array(d) * k.d / 2, np.tile(d, (len(mid), 1))) for d in ((0.0, 1.0), (1.0, 0.0))))
            away = -0.25 * np.linalg.norm(mid - [c.x, c.y], axis=1)
            self.known[key] = self.check(kind, np.concatenate(p), np.concatenate(n), np.concatenate([away, away]))
        return self.known[key]

    def can_walk(self, boxes: np.ndarray, zones: np.ndarray) -> bool:
        free = self.shape.difference(unary_union(shapely.box(*boxes.T))) if len(boxes) else self.shape
        path = free.buffer(-self.width / 2 + 0.005, join_style="mitre")
        near = self.width / 2 + 0.06
        for g in getattr(path, "geoms", [path]):
            if not g.is_empty and all(g.distance(d) <= near for d in self.doors):
                spots = shapely.box(*zones[zones[:, 0] < FAR / 2].T) if len(zones) else np.array([])
                return bool(len(spots) == 0 or (shapely.distance(g, spots) <= near).all())
        return False


# ------------------------------------------------------------------------------------------------ the pieces of a room, step by step
def _add(layout: Layout, more: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], score: float, room: int) -> Layout:
    items = tuple(Item(k, room, *(round(float(v), 4) for v in (*p, *n))) for k, p, n, _, _ in more)
    return Layout(layout.score + score, layout.items + items, np.concatenate([layout.boxes, *(b.reshape(1, 4) for *_, b, _ in more)]),
                  np.concatenate([layout.zones, *(z.reshape(-1, 4) for *_, z in more)]))


def _best(pl: Places, layout: Layout, value: float, room: int, most: int = TRY, extra: np.ndarray | None = None) -> list[Layout]:
    """The best places that go with a layout, not all next to each other."""
    if len(pl.p) == 0:
        return []
    ok = ~_hits(pl.box, layout.boxes) & ~_hits(pl.box, layout.zones) & ~_hits(pl.zones, layout.boxes).any(1)
    score = pl.score if extra is None else pl.score + extra
    out, used = [], []
    for j in np.argsort(-np.where(ok, score, -np.inf), kind="stable"):
        if not ok[j] or not np.isfinite(score[j]) or len(out) >= most:
            break
        if all(np.abs(pl.p[j] - p).max() > 0.45 or pl.n[j] @ n < 0.5 for p, n in used):
            used.append((pl.p[j], pl.n[j]))
            out.append(_add(layout, [(pl.kind, pl.p[j], pl.n[j], pl.box[j], pl.zones[j])], value + float(score[j]), room))
    return out


def _wall(*options: tuple[str, float]):
    """One of these pieces against a wall."""
    return lambda room, layout: [new for kind, value in options for new in _best(room.along_walls(kind), layout, value, room.i)]


def _free(*options: tuple[str, float]):
    """One of these pieces in the middle of the floor, but not between the sofa and the television."""
    def step(room: Room, layout: Layout) -> list[Layout]:
        view, out = [], []
        if sofa := next((i for i in layout.items if i.of.name == "Sofa"), None):
            if tv := next((i for i in layout.items if i.kind == "tv"), None):
                view = [sofa.rect(-0.35, 0.9, 0.35, abs((tv.x - sofa.x) * sofa.nx + (tv.y - sofa.y) * sofa.ny))]
        for kind, value in options:
            pl = room.standing_free(kind)
            out += _best(pl, layout, value, room.i, extra=-2.5 * _hits(pl.box, np.array(view).reshape(-1, 4)))
        return out
    return step


def _parked(room: Room, layout: Layout) -> list[Layout]:
    """A car straight behind the garage door, so that it can drive in and out."""
    if not room.gates:
        return []
    many = [(at + n * (BEHIND_CAR + 0.01 + deep) + along * aside, n, -deep - abs(aside)) for at, n, along in room.gates for deep in (0.0, 0.2, 0.4, 0.6) for aside in (0.0, 0.1, -0.1, 0.2, -0.2)]
    return _best(room.check("car", *(np.array(v) for v in zip(*many))), layout, 8.0, room.i)


def _next_to(kind: str, value: float, anchor: str, x: float, y: float, turn: int = 1, both: bool = False):
    """A piece at a fixed place next to one that is already there (its own axes). `both`: also on the other side."""
    def step(room: Room, layout: Layout) -> list[Layout]:
        found = next((i for i in layout.items if i.kind in anchor.split("|")), None)
        if found is None:
            return []
        out = [layout]
        for side in ((1, -1) if both else (1,)):
            shift = x + (found.of.w / 2 if x else 0)
            p, n = np.array([found.at(side * shift, y if turn > 0 else y + KINDS[kind].d)]), np.array([[found.nx, found.ny]]) * turn
            out += [new for old in out[:2] for new in _best(room.check(kind, p, n, np.zeros(1)), old, value, room.i)]
        return out[1:]
    return step


def _facing(kind: str, value: float, anchor: str):
    """Against a wall in front of the anchor, turned towards it."""
    def step(room: Room, layout: Layout) -> list[Layout]:
        found = next((i for i in layout.items if i.kind in anchor.split("|")), None)
        if found is None:
            return []
        pl = room.along_walls(kind)
        n = np.array([found.nx, found.ny])
        ahead = (pl.p - [found.x, found.y]) @ n - found.of.d
        aside = np.abs((pl.p - [found.x, found.y]) @ np.array([found.ny, -found.nx]))
        good = (pl.n @ n < -0.5) & (ahead > 1.5) & (ahead < 5.5) & (aside < 0.8)
        return _best(pl, layout, value, room.i, extra=np.where(good, -1.5 * aside - 0.2 * np.abs(ahead - 2.6), -np.inf))
    return step


def _row(kind: str, each: float, deep_enough: bool = True):
    """A row of the same units along one wall, as long as possible."""
    def step(room: Room, layout: Layout) -> list[Layout]:
        k, out = KINDS[kind], []
        for a, t, n, long in room.edges:
            count = int((long + 0.005) // k.w)
            if count < 1:
                continue
            for start in {0.0, round(long - count * k.w, 4), round((long - count * k.w) / 2, 4)}:
                p = a + (start + k.w * (np.arange(count) + 0.5))[:, None] * t
                pl = room.check(kind, p, np.tile(n, (count, 1)), np.zeros(count))
                ok = ~_hits(pl.box, layout.boxes) & ~_hits(pl.box, layout.zones)
                if ok.any():
                    pl = pl.pick(ok)
                    out.append(_add(layout, [(kind, *v) for v in zip(pl.p, pl.n, pl.box, pl.zones)], each * len(pl.p), room.i))
        return sorted(out, key=lambda o: -o.score)[:TRY]
    return step


ORDERS = {2: "sink stove", 3: "fridge sink stove", 4: "fridge sink counter stove", 5: "fridge counter sink counter stove",
          6: "fridge counter sink counter stove counter", 7: "fridge counter sink counter counter stove counter",
          8: "fridge counter sink counter counter stove counter counter"}
UNIT = 0.6


def _kitchen(room: Room, layout: Layout) -> list[Layout]:
    """A row of kitchen units along one wall, or around a corner."""
    rows = []
    for a, t, n, long in room.edges:
        for count in range(min(8, int((long + 0.005) / UNIT)), 1, -1):
            wide, seen = count * UNIT, 0
            for start in np.unique(np.concatenate([[0.0, long - wide], np.arange(0, long - wide, STEP)]).round(4)):
                first = a + t * start
                body = _rects((first + t * wide / 2)[None], n[None], (-wide / 2, 0, wide / 2, UNIT))
                if room.inside(body)[0] and not _hits(body, room.keep)[0]:
                    rows.append(([first + t * UNIT * (k + 0.5) for k in range(count)], [n] * count, t, start < 0.02, start > long - wide - 0.02))
                    seen += 1
                    if seen > 3:
                        break
    out = []
    for p, n, t, at_start, at_end in rows:
        shapes = [(p, n, None)]
        for there, back in ((at_start, True), (at_end, False)):  # around the corner at that end
            corner = (p[0] - t * UNIT / 2) if back else (p[-1] + t * UNIT / 2)
            into = t if back else -t  # the second row looks this way
            for m in range(4, 0, -1) if there else ():
                q = [corner + n[0] * UNIT * (k + 1.5) for k in range(m)]
                body = _rects((corner + n[0] * UNIT * (1 + m / 2))[None], into[None], (-m * UNIT / 2, 0, m * UNIT / 2, UNIT))
                behind = _rects((corner + n[0] * UNIT * (1 + m / 2))[None], into[None], (-m * UNIT / 2, -0.05, m * UNIT / 2, -0.01))
                if room.inside(body)[0] and not _hits(body, room.keep)[0] and not room.shape.intersects(box(*behind[0])) and len(p) + m in ORDERS:
                    chain = (list(p[::-1]) if back else list(p)), [n[0]] * len(p)
                    shapes.append((chain[0] + q, chain[1] + [into] * m, len(p) - 1))
                    break
        for points, looks, corner in shapes:
            for turned in (False, True):
                order = ORDERS[len(points)].split()[::-1 if turned else 1]
                if corner is not None and order[corner] != "counter":
                    spare = [k for k, o in enumerate(order) if o == "counter"]
                    if not spare:
                        continue
                    k = min(spare, key=lambda k: abs(k - corner))
                    order[corner], order[k] = order[k], order[corner]
                units, value = [], 1.1 * min(len(points), 7) + 3.0 * ("fridge" in order) + 8.0 + (0.6 if corner is not None else 0.0)
                for kind, q, look in zip(order, points, looks):
                    pl = room.check(kind, np.array([q]), np.array([look]), np.zeros(1))
                    if len(pl.p) == 0:
                        break
                    under = _hits(pl.box, room.windows)[0]
                    value += {"sink": 0.6, "stove": -1.5}.get(kind, 0.0) * under
                    units.append((kind, pl.p[0], pl.n[0], pl.box[0], pl.zones[0]))
                else:
                    boxes, zones = np.array([u[3] for u in units]), np.concatenate([u[4] for u in units])
                    if not (_hits(boxes, layout.boxes).any() or _hits(boxes, layout.zones).any() or _hits(zones, layout.boxes).any() or _hits(zones, boxes).any()):
                        out.append(_add(layout, units, value, room.i))
    return sorted(out, key=lambda o: -o.score)[:2 * KEEP]


BED = _wall(("double bed", 11.0), ("single bed", 7.5))
WARDROBE = _wall(("wardrobe 180", 5.0), ("wardrobe 120", 4.4), ("wardrobe 60", 2.5))
PLANT = _wall(("plant", -0.4))  # only in a corner: that is worth a point
TABLE = _free(("table for 6", 5.0), ("table for 4", 4.5), ("table for 2", 3.0))


def role(room: Room, others: list[Room], table: bool = False) -> tuple[bool, bool, bool]:
    """All that the pieces of a room depend on besides the room itself: does it get the dining table, is it the largest bathroom,
    is there a utility room? `table`: the home already has a dining table."""
    bathing = [r.area for r in others if r.kind == "bath" and r.name not in ("Toilet", "Sauna")]
    return (not table and (room.kind != "living" or room.area >= max(r.area for r in others if r.kind == room.kind)), not bathing or room.area >= max(bathing),
            any(r.kind == "utility" for r in others))


def recipe(room: Room, table_here: bool, first: bool, utility: bool) -> list:
    """What belongs in a room, most important first."""
    sit = [_wall(("sofa", 9.0), ("small sofa", 6.5)), _facing("tv", 3.0, "sofa|small sofa"), _next_to("coffee table", 2.0, "sofa|small sofa", 0, 1.3)]
    extras = [_wall(("bookcase", 1.6)), _wall(("armchair", 1.2)), PLANT]
    if room.name in ("Studio", "Studio room"):
        return [BED, *sit, WARDROBE, TABLE, *extras]
    if room.name == "Office":
        return [_wall(("desk", 6.0)), _wall(("bookcase", 3.0)), _wall(("bookcase", 1.5)), _wall(("armchair", 1.5)), PLANT]
    if room.name == "Library":
        return [_wall(("bookcase", 4.0)), _wall(("bookcase", 3.0)), _wall(("armchair", 3.0)), _wall(("bookcase", 2.0)), _wall(("desk", 2.0)), PLANT]
    if room.name == "Gym":
        return [PLANT]
    if room.kind == "living":
        return [*sit, *([TABLE] if table_here else []), *extras]
    if room.kind == "bedroom":
        return [BED, WARDROBE, _next_to("nightstand", 0.8, "double bed|single bed", 0.23, 0, both=True), *([_wall(("desk", 2.0))] if room.area > 10 else []), PLANT]
    if room.kind == "kitchen":
        return [_kitchen, _free(*((("table for 6", 4.2), ("table for 4", 4.0)) if table_here else ()), ("table for 2", 3.0))]
    if room.kind == "dining":
        return [_free(("table for 8", 8.0), ("table for 6", 7.6), ("table for 4", 6.5), ("table for 2", 5.0)), _wall(("sideboard", 2.0)), PLANT]
    if room.name == "Toilet":
        return [_wall(("toilet", 8.0)), _wall(("basin", 4.4), ("small basin", 4.0))]
    if room.name == "Sauna":
        return [_wall(("sauna bench", 6.0)), _wall(("sauna stove", 3.0))]
    if room.kind == "bath":
        return [_wall(("toilet", 8.0)), _wall(("bathtub", 6.4 if first else 5.0), ("shower", 6.0), ("small shower", 5.4)), _wall(("basin", 5.0), ("small basin", 4.0)),
                *([_wall(("washer", 1.6))] if first and not utility else [])]
    if room.kind == "closet":
        return [_row("clothes rail", 1.0), _row("shelves", 0.6)]
    if room.kind == "storage":
        return [_row("shelves", 1.0), _row("shelves", 0.8)]
    if room.kind == "utility":
        return [_wall(("washer", 4.0)), _wall(("sink", 2.0)), _row("counter", 0.5), _row("shelves", 0.4)]
    if room.kind == "garage":
        return [_parked, _row("shelves", 0.5)]
    if room.kind == "entry":
        return [_wall(("shoe cabinet", 2.0))]
    return []


def furnish_room(room: Room, *what: bool) -> tuple:
    layouts = [Layout(0.0, (), np.zeros((0, 4)), np.zeros((0, 4)))]
    for step in recipe(room, *what):
        more = sorted([new for old in layouts for new in step(room, old)] + layouts, key=lambda o: -o.score)
        layouts, seen = [], set()
        for new in more:
            key = frozenset(new.items)
            if key not in seen and (len(new.items) == 0 or not room.walkable or room.can_walk(new.boxes, new.zones)):
                layouts.append(new)
                if len(layouts) == KEEP:
                    break
            seen.add(key)
    return layouts[0].items if layouts else ()


# What a room cannot do without: (pieces, any of which will do; what to say when there is no place for one)
NEEDS = {"bedroom": [("double bed|single bed", "a bed")], "kitchen": [("sink", "a sink and a stove"), ("fridge", "a fridge")],
         "living": [("sofa|small sofa", "a sofa")], "dining": [("table for 2|table for 4|table for 6|table for 8", "a table")],
         "bath": [("toilet", "a toilet"), ("bathtub|shower|small shower", "a shower"), ("basin|small basin", "a washbasin")], "garage": [("car", "a car")]}
NEEDS_NAME = {"Toilet": [("toilet", "a toilet")], "Sauna": [("sauna bench", "a bench")], "Office": [("desk", "a desk")], "Library": [("bookcase", "a bookcase")], "Gym": [],
              "Studio": [("double bed|single bed", "a bed")], "Studio room": [("double bed|single bed", "a bed")]}


def furnish(plan: dict, groups: list[int], known: dict | None = None) -> dict:
    """{"items": the pieces, "missing": {room: what has no place there}, "hung": which way each door opens,
    "doors_hit": how many pairs of doors still hit each other, "small_living": is a bedroom larger than the living room?,
    "dark_kitchen": is there a kitchen without daylight?, "shower_behind": is every shower behind a bedroom?}. The plan itself is not changed.

    A door is turned when a room gets something it can't do without that way, as in a small bathroom whose door opens into the hall.
    `known` remembers furnished rooms: given to several plans that share most of their rooms, it saves time and changes nothing.
    "names": a second bathroom without space for a shower is a toilet, as most second bathrooms in real homes are."""
    names, doors, known = plan.get("names") or room_names(groups, plan), Doors(plan), {} if known is None else known

    def all_rooms(way: tuple) -> tuple[list, dict]:
        rooms = [Room(i, plan, groups, names, doors.swings(way)) for i in range(len(plan["rooms"]))]
        items, missing = [], {}
        for room in sorted(rooms, key=lambda r: ("dining", "kitchen").index(r.kind) if r.kind in ("dining", "kitchen") else 2):
            table = any(i.kind in ("table for 4", "table for 6", "table for 8") for i in items)
            what = role(room, rooms, table)
            key = room.i, room.name, room.kind, what, room.shape.wkb, room.keep.tobytes(), room.windows.tobytes(), tuple(d.bounds for d in room.doors), len(room.gates)
            if key not in known:
                known[key] = furnish_room(room, *what)
            items += known[key]
            have = {i.kind for i in known[key]}
            gone = [what for some, what in NEEDS_NAME.get(room.name, NEEDS.get(room.kind, [])) if not have & set(some.split("|"))]
            if room.kind == "garage" and not room.gates:
                gone = ["a garage door"]
            if gone:
                missing[room.i] = gone
        return items, missing

    count = lambda missing: sum(map(len, missing.values()))
    items, missing = all_rooms(doors.best)
    for i in [] if plan.get("hung") else sorted(missing):
        for way in doors.turned(i):
            if count((new := all_rooms(way))[1]) < count(missing):
                doors.best, (items, missing) = way, new
                break
    baths, washed = [i for i, g in enumerate(groups) if GROUPS[g] == "bath"], {i.room for i in items if i.kind in ("bathtub", "shower", "small shower")}
    if washed and (small := [i for i in baths if missing.get(i) == ["a shower"]]):
        names = numbered([TOILET if i in small else n for i, n in enumerate(names)])
        items, missing = all_rooms(doors.best)
    elif baths and not washed:  # a home without any shower
        i = max(baths, key=lambda i: plan["rooms"][i].area)
        missing[i] = [w for w in missing.get(i, []) if w != "a shower"] + ["a shower"]
    return {"items": items, "missing": missing, "names": names, "hung": doors.best, "doors_hit": doors.hits(doors.best),
            "small_living": small_living([GROUPS[g] for g in groups], [r.area for r in plan["rooms"]]), "dark_kitchen": dark_kitchen(plan, groups),
            "shower_behind": shower_behind(plan, groups, {i.room for i in items if i.kind in ("bathtub", "shower", "small shower")})}


def dark_kitchen(plan: dict, groups: list[int]) -> bool:
    """Is there a kitchen without a window that is not open to a room with one either?"""
    light = {w["room"] for w in plan["windows"]} | {i for d in plan["doors"] if d.get("open") for i in d["rooms"]}
    return any(GROUPS[g] == "kitchen" and i not in light for i, g in enumerate(groups))


def shower_behind(plan: dict, groups: list[int], showers: set[int]) -> bool:
    """In a home with several bedrooms: do you have to walk through one of them to every shower? (None of 80 validation homes.)"""
    kind = [GROUPS[g] for g in groups]
    next_to = lambda i: [j for d in plan["doors"] if i in d["rooms"] for j in d["rooms"] if j != i]
    return kind.count("bedroom") > 1 and bool(showers) and all(next_to(i) and all(kind[j] == "bedroom" for j in next_to(i)) for i in showers)


def faults(furniture: dict) -> int:
    """How much is wrong with a plan that passed every check: pieces without a place, doors that hit each other, a living room
    that is smaller than a bedroom, a kitchen without daylight, and showers that are all behind a bedroom."""
    return furniture["shower_behind"] + sum(map(len, furniture["missing"].values())) + furniture["doors_hit"] + furniture["small_living"] + furniture["dark_kitchen"]


SAY = ("double bed", "single bed", "wardrobe 180", "wardrobe 120", "wardrobe 60", "desk", "sofa", "small sofa", "table for 8", "table for 6", "table for 4", "table for 2",
       "bathtub", "shower", "small shower", "washer", "bookcase", "sauna bench", "car")


def in_words(items: list[Item], missing: dict, room: int) -> tuple[str, str]:
    """("Double bed, wardrobe", "no space for a desk") for one room."""
    have = [i.kind for i in items if i.room == room]
    units = sum(k in ("fridge", "sink", "stove", "counter") for k in have)
    words = [KINDS[k].name.lower() for k in dict.fromkeys(sorted((k for k in have if k in SAY), key=SAY.index))]
    if "fridge" in have or "stove" in have:
        words.insert(0, f"{units * UNIT:.1f} m of kitchen units")
    text = ", ".join(words)
    return text[:1].upper() + text[1:], f"No space for {' or '.join(missing[room])}" if room in missing else ""
