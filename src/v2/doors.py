"""Which way the doors open. Every door has four ways: into the room on either side, with its hinge at either end.

A door prefers the smaller room, with its hinge next to a corner, so that the open door rests against a wall. The front door opens
inwards when it can. All doors of a home are chosen together: two doors that hit each other are worse than a door that opens the other way."""

from __future__ import annotations

from itertools import product

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

HIT_M2 = 0.02                                    # two open doors may share this much floor
TIGHT, OUT, HIT, LARGER, OPEN = 8, 6, 4, 1, 0.5  # what is wrong with a way to open: no space for it; the front door outwards; hits another door; into the larger room; no wall behind it


def _ways(door: dict, plan: dict) -> list[tuple[float, tuple]]:
    """(how bad, (hinge, closed end, open end)) of the four ways one door can open."""
    x0, y0, x1, y1 = door["box"].bounds
    mid, radius, depth = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), max(x1 - x0, y1 - y0), min(x1 - x0, y1 - y0) / 2
    along = np.array([1.0, 0.0]) if x1 - x0 > y1 - y0 else np.array([0.0, 1.0])
    around = [plan["rooms"][i] for i in ((door["room"],) if "room" in door else door["rooms"])]
    smallest, out = min(r.area for r in around), []
    for normal in (along[::-1], -along[::-1]):
        face = mid + normal * depth
        room = next((r for r in around if r.distance(Point(face + normal * 0.05)) < 1e-6), None)
        ends = [face - along * radius / 2, face + along * radius / 2]
        leaf = Polygon([ends[0], ends[1], ends[1] + normal * radius, ends[0] + normal * radius])
        side = OUT if room is None else TIGHT * (leaf.difference(room).area >= 0.05 * leaf.area) + LARGER * (room.area > smallest)
        free = [room is not None and room.contains(Point(ends[k] + (2 * k - 1) * along * 0.25 + normal * 0.05)) for k in (0, 1)]
        first = int(free[0] and not free[1])  # the end nearest a corner
        out += [(side + OPEN * (k != first), (ends[k], ends[1 - k], ends[k] + normal * radius)) for k in (0, 1)]
    return out


def _floor(hinge, shut, wide) -> Polygon:
    """The floor a door passes over: a quarter of a circle."""
    a, b = shut - hinge, wide - hinge
    return Polygon([hinge, *(hinge + np.cos(t) * a + np.sin(t) * b for t in np.linspace(0, np.pi / 2, 9))])


class Doors:
    """The ways of all doors of a plan that have a leaf (not the garage doors, which go up, and not wide openings). `best` is one number (0 to 3) for each door."""

    def __init__(self, plan: dict):
        self.doors = [d for d in plan["doors"] if not d.get("open")] + plan["entrances"]
        ways = [_ways(d, plan) for d in self.doors]
        n = len(ways)
        self.bad = np.array([[bad for bad, _ in w] for w in ways]).reshape(n, 4)
        self.at = [[at for _, at in w] for w in ways]
        floors = np.array([_floor(*at) for w in self.at for at in w], object)
        i, j = np.triu_indices(4 * n, 1)
        both = np.zeros((4 * n, 4 * n), bool)
        both[i, j] = shapely.area(shapely.intersection(floors[i], floors[j])) > HIT_M2
        self.hit = (both | both.T).reshape(n, 4, n, 4)
        self.best = plan.get("hung") or self._choose()

    def cost(self, way) -> float:
        k = np.arange(len(way))
        return self.bad[k, way].sum() + HIT * self.hits(way)

    def hits(self, way) -> int:
        k = np.arange(len(way))
        return int(np.triu(self.hit[k, way][:, k, way], 1).sum())

    def _choose(self) -> tuple[int, ...]:
        """Every door its own best way, then one or two doors at a time are turned as long as that helps."""
        way = self.bad.argmin(1) if len(self.bad) else np.zeros(0, int)
        n, now = len(way), self.cost(way)
        while True:
            k = np.arange(n)
            pairs = [(a, b) for a, b in zip(*np.nonzero(np.triu(self.hit[k, way][:, k, way], 1)))]
            tries = []
            for group in sorted({g for a, b in pairs for g in ((a,), (b,), (a, b))}):
                for ways in product(range(4), repeat=len(group)):
                    new = way.copy()
                    new[list(group)] = ways
                    tries.append((self.cost(new), tuple(new.tolist())))
            if not tries or min(tries)[0] >= now:
                return tuple(way.tolist())
            now, way = min(tries)[0], np.array(min(tries)[1])

    def swings(self, way=None) -> list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]]:
        """(opening, hinge, closed leaf end, open leaf end) of every door."""
        return [(d, *at[k]) for d, at, k in zip(self.doors, self.at, self.best if way is None else way)]

    def turned(self, room: int):
        """Other ways to hang one of this room's doors, best first, with no more doors that hit each other and none in too small a place."""
        out = []
        for d, door in enumerate(self.doors):
            if room in door.get("rooms", ()):
                out += [(self.cost(new), new) for k in range(4) if self.bad[d, k] < OUT for new in ((*self.best[:d], k, *self.best[d + 1:]),)
                        if new != self.best and self.hits(new) <= self.hits(self.best)]
        return [new for _, new in sorted(out)]


def hang(plan: dict) -> list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]]:
    """(opening, hinge, closed leaf end, open leaf end) of every door. plan["hung"], if there, says which way each one opens."""
    return Doors(plan).swings()


def hits(swings: list) -> int:
    """How many pairs of doors hit each other."""
    floors = [_floor(*s[1:]) for s in swings]
    return sum(a.intersection(b).area > HIT_M2 for i, a in enumerate(floors) for b in floors[i + 1:])
