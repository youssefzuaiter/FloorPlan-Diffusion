"""The pieces of furniture: real sizes, the symbol in the plan, the 3D shape, and the free floor each one needs.

Every piece is described once, in its own axes: x runs along the wall (0 = the middle of the piece), y from the wall into the
room, z up, all in metres. The picture, the 3D model, the CAD drawing and the Blender file are all made from this.
"""

from __future__ import annotations

from dataclasses import dataclass, field

WOOD, PALE, CLOTH, GREEN, WHITE, STEEL, BLACK, LINEN, BLUE, LEAF, TOP, CLEAR = (
    "#b08a5f", "#d9c09a", "#cfcabd", "#5d7f71", "#f5f5f1", "#b4bbbd", "#2b2f30", "#f4efe5", "#7f9dae", "#4f7d55", "#8a8f8c", "#bfe0ea")


@dataclass(frozen=True)
class Kind:
    name: str
    w: float
    d: float
    h: float
    lines: tuple   # the symbol: ("rect", x0, y0, x1, y1, corner radius), ("oval", x0, y0, x1, y1) or ("line", x0, y0, x1, y1)
    parts: tuple   # the 3D shape: ("box" or "oval", x0, y0, z0, x1, y1, z1, colour)
    zones: tuple = ((0.0, ()),)  # ways to use it: (points lost, rectangles of floor that must stay free)
    likes: dict = field(default_factory=dict)  # points for a place: corner, middle (of the wall), window, far (from the door)


def _rect(x0, y0, x1, y1, r=0.0):
    return ("rect", x0, y0, x1, y1, r)


def _line(*c):
    return ("line", *c)


def _oval(*c):
    return ("oval", *c)


def _box(x0, y0, z0, x1, y1, z1, color):
    return ("box", x0, y0, z0, x1, y1, z1, color)


def _tube(x0, y0, z0, x1, y1, z1, color):
    return ("oval", x0, y0, z0, x1, y1, z1, color)


def _front(w: float, d: float, deep: float, side: float = 0.0):
    """Free floor in front of a piece, `deep` metres, a little wider than the piece by `side`."""
    return (-w / 2 - side, d, w / 2 + side, d + deep)


def _legs(x0, y0, x1, y1, z, color, t=0.05):
    return tuple(_box(x, y, 0, x + t, y + t, z, color) for x in (x0, x1 - t) for y in (y0, y1 - t))


# ------------------------------------------------------------------------------------------------ bedroom
def _bed(name: str, w: float, pillows: tuple) -> Kind:
    a, d = w / 2, 2.05
    side = lambda s, wide: (min(s * a, s * (a + wide)), 0.55, max(s * a, s * (a + wide)), d)
    foot = (-a, d, a, d + 0.45)
    ways = ((0.0, (side(-1, 0.55), side(1, 0.55))), (2.0, (side(-1, 0.6), foot)), (2.0, (side(1, 0.6), foot))) if w > 1.2 else \
        ((0.0, (side(-1, 0.6),)), (0.0, (side(1, 0.6),)))
    return Kind(name, w, d, 0.55,
                (_rect(-a, 0, a, d, 0.04), *(_rect(x0, 0.12, x1, 0.5, 0.07) for x0, x1 in pillows), _line(-a, 0.62, a, 0.62), _line(-a, 0.86, a, 0.86)),
                (_box(-a, 0, 0, a, 0.06, 0.95, WOOD), _box(-a, 0.06, 0.08, a, d, 0.28, WOOD), _box(-a + 0.03, 0.06, 0.28, a - 0.03, d - 0.03, 0.48, LINEN),
                 _box(-a, 0.62, 0.3, a, d, 0.53, BLUE), *(_box(x0, 0.12, 0.48, x1, 0.5, 0.58, WHITE) for x0, x1 in pillows)),
                ways, {"middle": 1.2, "window": -0.8, "far": 0.35, "corner": 0.0 if w > 1.2 else 1.0})


def _wardrobe(w: float) -> Kind:
    a, n = w / 2, round(w / 0.6)
    doors = [(-a + k * 0.6, -a + (k + 1) * 0.6) for k in range(n)]
    hangers = tuple(_line(x, 0.13, x, 0.47) for k in range(3 * n) for x in (-a + 0.1 + 0.2 * k,))
    return Kind("Wardrobe", w, 0.6, 2.1, (_rect(-a, 0, a, 0.6), _line(-a, 0.3, a, 0.3), *hangers),
                (_box(-a, 0, 0, a, 0.57, 2.1, PALE), *(_box(x0 + 0.01, 0.57, 0.05, x1 - 0.01, 0.6, 2.08, WHITE) for x0, x1 in doors)),
                ((0.0, (_front(w, 0.6, 0.6),)),), {"corner": 1.0, "window": -9.0, "far": -0.1})


def _desk() -> Kind:
    return Kind("Desk", 1.2, 1.0, 0.75, (_rect(-0.24, 0.62, 0.24, 1.0, 0.08), _rect(-0.6, 0, 0.6, 0.6), _rect(-0.3, 0.07, 0.3, 0.12), _rect(-0.22, 0.28, 0.22, 0.42)),
                (_box(-0.6, 0, 0.71, 0.6, 0.6, 0.75, WOOD), *_legs(-0.58, 0.02, 0.58, 0.58, 0.71, BLACK), _box(-0.3, 0.07, 0.85, 0.3, 0.1, 1.2, BLACK),
                 _box(-0.05, 0.06, 0.75, 0.05, 0.12, 0.9, BLACK), *_chair(0.0, 0.62, 1, GREEN)),
                ((0.0, (_front(0.6, 1.0, 0.35),)),), {"window": 0.6, "corner": 0.4})


def _chair(x: float, y: float, back: int, color: str = WOOD, w: float = 0.42, d: float = 0.38) -> tuple:
    """A chair from y to y + d. Its back is on the far side (1) or on the near side (-1)."""
    y0, y1 = (y + d - 0.05, y + d) if back > 0 else (y, y + 0.05)
    return (*_legs(x - w / 2, y, x + w / 2, y + d, 0.43, BLACK, 0.035), _box(x - w / 2, y, 0.43, x + w / 2, y + d, 0.48, color), _box(x - w / 2, y0, 0.48, x + w / 2, y1, 0.88, color))


# ------------------------------------------------------------------------------------------------ living and dining
def _sofa(w: float, seats: int) -> Kind:
    a, arm, seat = w / 2, 0.17, (w - 0.34) / seats
    cushions = [(-a + arm + k * seat, -a + arm + (k + 1) * seat) for k in range(seats)]
    return Kind("Sofa" if seats > 1 else "Armchair", w, 0.9, 0.8,
                (_rect(-a, 0, a, 0.9, 0.09), _rect(-a, 0, a, 0.24, 0.07), _rect(-a, 0.1, -a + arm, 0.9, 0.06), _rect(a - arm, 0.1, a, 0.9, 0.06),
                 *(_rect(x0, 0.24, x1, 0.86, 0.05) for x0, x1 in cushions)),
                (_box(-a, 0, 0.06, a, 0.9, 0.3, CLOTH), _box(-a, 0, 0.3, a, 0.22, 0.8, CLOTH), _box(-a, 0.22, 0.3, -a + arm, 0.9, 0.6, CLOTH),
                 _box(a - arm, 0.22, 0.3, a, 0.9, 0.6, CLOTH), *(_box(x0 + 0.01, 0.24, 0.3, x1 - 0.01, 0.88, 0.44, GREEN) for x0, x1 in cushions)),
                ((0.0, (_front(w, 0.9, 0.4),)),), {"middle": 0.8, "window": -0.3, "far": 0.25} if seats > 1 else {"window": 0.3, "corner": 0.3})


def _table(name: str, w: float, across: tuple[float, ...]) -> Kind:
    """A dining table with chairs on its two long sides."""
    a = w / 2
    chairs = tuple(_rect(x - 0.21, y, x + 0.21, y + 0.36, 0.07) for x in across for y in (0.0, 1.24))
    return Kind(name, w, 1.6, 0.75, (*chairs, _rect(-a, 0.38, a, 1.22, 0.04)),
                (_box(-a, 0.38, 0.71, a, 1.22, 0.75, WOOD), *_legs(-a + 0.05, 0.43, a - 0.05, 1.17, 0.71, WOOD, 0.06),
                 *(p for x in across for p in (*_chair(x, 0.0, -1, PALE, d=0.36), *_chair(x, 1.24, 1, PALE, d=0.36)))),
                ((0.0, ((-a, -0.3, a, 0.0), (-a, 1.6, a, 1.9))),), {"window": 0.4})


KINDS: dict[str, Kind] = {
    "double bed": _bed("Double bed", 1.6, ((-0.72, -0.06), (0.06, 0.72))),
    "single bed": _bed("Single bed", 0.9, ((-0.34, 0.34),)),
    "nightstand": Kind("Nightstand", 0.45, 0.4, 0.5, (_rect(-0.225, 0, 0.225, 0.4), _oval(-0.11, 0.09, 0.11, 0.31)),
                       (_box(-0.225, 0, 0, 0.225, 0.4, 0.5, WOOD), _tube(-0.03, 0.17, 0.5, 0.03, 0.23, 0.7, STEEL), _tube(-0.1, 0.1, 0.7, 0.1, 0.3, 0.88, LINEN))),
    "wardrobe 180": _wardrobe(1.8), "wardrobe 120": _wardrobe(1.2), "wardrobe 60": _wardrobe(0.6),
    "desk": _desk(),
    "sofa": _sofa(2.1, 3), "small sofa": _sofa(1.5, 2), "armchair": _sofa(0.85, 1),
    "coffee table": Kind("Coffee table", 1.0, 0.55, 0.4, (_rect(-0.5, 0, 0.5, 0.55, 0.08),), (_box(-0.5, 0, 0.35, 0.5, 0.55, 0.4, WOOD), *_legs(-0.46, 0.04, 0.46, 0.51, 0.35, BLACK, 0.04))),
    "tv": Kind("TV", 1.5, 0.4, 0.45, (_rect(-0.75, 0, 0.75, 0.4), _rect(-0.6, 0.14, 0.6, 0.2)),
               (_box(-0.75, 0, 0.08, 0.75, 0.4, 0.45, PALE), _box(-0.6, 0.14, 0.5, 0.6, 0.18, 1.17, BLACK), _box(-0.15, 0.1, 0.45, 0.15, 0.24, 0.5, BLACK)),
               ((0.0, (_front(1.5, 0.4, 0.4),)),), {"window": -0.4}),
    "bookcase": Kind("Bookcase", 1.2, 0.32, 1.9, (_rect(-0.6, 0, 0.6, 0.32), _line(-0.2, 0, -0.2, 0.32), _line(0.2, 0, 0.2, 0.32), _line(-0.6, 0.06, 0.6, 0.06)),
                     (_box(-0.6, 0, 0, 0.6, 0.02, 1.9, PALE), *(_box(x, 0, 0, x + 0.03, 0.32, 1.9, PALE) for x in (-0.6, -0.215, 0.185, 0.57)),
                      *(_box(-0.6, 0, z, 0.6, 0.32, z + 0.03, PALE) for z in (0.0, 0.46, 0.93, 1.4, 1.87)),
                      *(_box(x, 0.05, z + 0.03, x + w, 0.24, z + 0.03 + h, c) for x, z, w, h, c in ((-0.55, 0.46, 0.24, 0.27, GREEN), (-0.15, 0.93, 0.2, 0.25, BLUE), (0.25, 0.46, 0.27, 0.3, WOOD), (0.25, 1.4, 0.2, 0.26, GREEN), (-0.52, 1.4, 0.26, 0.24, BLUE)))),
                     ((0.0, (_front(1.2, 0.32, 0.5),)),), {"corner": 0.6, "window": -9.0}),
    "plant": Kind("Plant", 0.4, 0.4, 1.1, (_oval(-0.2, 0, 0.2, 0.4), _line(0, 0.2, 0, 0.02), _line(0, 0.2, 0.16, 0.29), _line(0, 0.2, -0.16, 0.29), _line(0, 0.2, 0.1, 0.05), _line(0, 0.2, -0.1, 0.05), _line(0, 0.2, 0, 0.38)),
                  (_tube(-0.13, 0.07, 0, 0.13, 0.33, 0.32, WHITE), _tube(-0.02, 0.18, 0.32, 0.02, 0.22, 0.6, WOOD), _tube(-0.2, 0.0, 0.55, 0.2, 0.4, 0.85, LEAF), _tube(-0.14, 0.06, 0.85, 0.14, 0.34, 1.1, LEAF)),
                  likes={"corner": 1.0, "window": 0.2}),
    "table for 8": _table("Table for 8", 2.4, (-0.9, -0.3, 0.3, 0.9)), "table for 6": _table("Table for 6", 1.8, (-0.6, 0.0, 0.6)),
    "table for 4": _table("Table for 4", 1.2, (-0.3, 0.3)), "table for 2": _table("Table for 2", 0.75, (0.0,)),
    "sideboard": Kind("Sideboard", 1.4, 0.42, 0.8, (_rect(-0.7, 0, 0.7, 0.42), _line(0, 0, 0, 0.42), _line(-0.7, 0.38, 0.7, 0.38)),
                      (_box(-0.7, 0, 0.1, 0.7, 0.42, 0.8, WOOD), *_legs(-0.65, 0.04, 0.65, 0.38, 0.1, BLACK)), ((0.0, (_front(1.4, 0.42, 0.45),)),), {"window": -0.3}),
    # -------------------------------------------------------------------------------------------- kitchen, in units of 60 cm
    "counter": Kind("Kitchen unit", 0.6, 0.6, 0.9, (_rect(-0.3, 0, 0.3, 0.6),), (_box(-0.3, 0, 0, 0.3, 0.57, 0.87, WHITE), _box(-0.3, 0, 0.87, 0.3, 0.6, 0.9, TOP))),
    "sink": Kind("Sink", 0.6, 0.6, 0.9, (_rect(-0.3, 0, 0.3, 0.6), _rect(-0.22, 0.13, 0.22, 0.49, 0.06), _oval(-0.03, 0.28, 0.03, 0.34), _line(0, 0.05, 0, 0.2)),
                 (_box(-0.3, 0, 0, 0.3, 0.57, 0.87, WHITE), _box(-0.3, 0, 0.87, 0.3, 0.6, 0.9, TOP), _box(-0.22, 0.13, 0.9, 0.22, 0.49, 0.905, STEEL), _box(-0.015, 0.05, 0.9, 0.015, 0.08, 1.15, STEEL), _box(-0.015, 0.05, 1.12, 0.015, 0.22, 1.15, STEEL)),
                 ((0.0, (_front(0.6, 0.6, 0.75),)),)),
    "stove": Kind("Stove", 0.6, 0.6, 0.9, (_rect(-0.3, 0, 0.3, 0.6), *(_oval(x - r, y - r, x + r, y + r) for x, y, r in ((-0.14, 0.17, 0.09), (0.14, 0.17, 0.07), (-0.14, 0.42, 0.07), (0.14, 0.42, 0.09)))),
                  (_box(-0.3, 0, 0, 0.3, 0.57, 0.87, STEEL), _box(-0.25, 0.57, 0.15, 0.25, 0.59, 0.7, BLACK), _box(-0.3, 0, 0.87, 0.3, 0.6, 0.9, TOP), _box(-0.28, 0.04, 0.9, 0.28, 0.56, 0.908, BLACK)),
                  ((0.0, (_front(0.6, 0.6, 0.75),)),)),
    "fridge": Kind("Fridge", 0.6, 0.6, 1.85, (_rect(-0.3, 0, 0.3, 0.6), _line(-0.3, 0.54, 0.3, 0.54), _line(-0.3, 0, 0.3, 0.54), _line(0.3, 0, -0.3, 0.54)),
                   (_box(-0.3, 0, 0, 0.3, 0.56, 1.85, STEEL), _box(-0.295, 0.56, 0.02, 0.295, 0.6, 1.2, WHITE), _box(-0.295, 0.56, 1.22, 0.295, 0.6, 1.84, WHITE)),
                   ((0.0, (_front(0.6, 0.6, 0.7),)),)),
    # -------------------------------------------------------------------------------------------- bathroom
    "toilet": Kind("Toilet", 0.38, 0.68, 0.8, (_rect(-0.19, 0, 0.19, 0.18, 0.03), _oval(-0.18, 0.18, 0.18, 0.68), _oval(-0.12, 0.25, 0.12, 0.6)),
                   (_box(-0.19, 0, 0.35, 0.19, 0.17, 0.8, WHITE), _tube(-0.18, 0.16, 0, 0.18, 0.68, 0.42, WHITE), _tube(-0.12, 0.25, 0.42, 0.12, 0.6, 0.425, STEEL)),
                   ((0.0, ((-0.32, 0.0, 0.32, 1.13),)),), {"window": -0.2}),
    "basin": Kind("Washbasin", 0.6, 0.46, 0.85, (_rect(-0.3, 0, 0.3, 0.46, 0.05), _oval(-0.21, 0.12, 0.21, 0.41), _line(0, 0.04, 0, 0.16)),
                  (_box(-0.27, 0, 0.3, 0.27, 0.42, 0.75, PALE), _box(-0.3, 0, 0.75, 0.3, 0.46, 0.85, WHITE), _tube(-0.21, 0.12, 0.85, 0.21, 0.41, 0.853, STEEL), _box(-0.012, 0.05, 0.85, 0.012, 0.15, 1.0, STEEL), _box(-0.3, 0, 1.15, 0.3, 0.02, 1.85, CLEAR)),
                  ((0.0, (_front(0.6, 0.46, 0.55),)),), {"window": -0.6}),
    "small basin": Kind("Small washbasin", 0.4, 0.28, 0.85, (_rect(-0.2, 0, 0.2, 0.28, 0.04), _oval(-0.13, 0.07, 0.13, 0.25)),
                        (_box(-0.2, 0, 0.72, 0.2, 0.28, 0.85, WHITE), _tube(-0.13, 0.07, 0.85, 0.13, 0.25, 0.853, STEEL)), ((0.0, (_front(0.4, 0.28, 0.5),)),), {"window": -0.6, "corner": 0.2}),
    "shower": Kind("Shower", 0.9, 0.9, 2.0, (_rect(-0.45, 0, 0.45, 0.9), _line(-0.45, 0, 0.45, 0.9), _line(-0.45, 0.9, 0.45, 0), _oval(-0.06, 0.39, 0.06, 0.51)),
                   (_box(-0.45, 0, 0, 0.45, 0.9, 0.06, WHITE), _box(-0.45, 0.88, 0.06, 0.0, 0.9, 1.95, CLEAR), _tube(-0.1, 0.05, 2.0, 0.1, 0.25, 2.02, STEEL), _box(-0.012, 0.0, 1.0, 0.012, 0.024, 2.02, STEEL)),
                   ((0.0, (_front(0.7, 0.9, 0.55),)),), {"corner": 2.5, "window": -2.0}),
    "small shower": Kind("Shower", 0.8, 0.8, 2.0, (_rect(-0.4, 0, 0.4, 0.8), _line(-0.4, 0, 0.4, 0.8), _line(-0.4, 0.8, 0.4, 0), _oval(-0.06, 0.34, 0.06, 0.46)),
                         (_box(-0.4, 0, 0, 0.4, 0.8, 0.06, WHITE), _box(-0.4, 0.78, 0.06, 0.0, 0.8, 1.95, CLEAR), _tube(-0.1, 0.05, 2.0, 0.1, 0.25, 2.02, STEEL), _box(-0.012, 0.0, 1.0, 0.012, 0.024, 2.02, STEEL)),
                         ((0.0, (_front(0.6, 0.8, 0.5),)),), {"corner": 2.5, "window": -2.0}),
    "bathtub": Kind("Bathtub", 1.7, 0.75, 0.56, (_rect(-0.85, 0, 0.85, 0.75, 0.04), _rect(-0.77, 0.07, 0.77, 0.68, 0.26), _oval(-0.66, 0.34, -0.59, 0.41)),
                    (_box(-0.85, 0, 0, 0.85, 0.75, 0.2, WHITE), _box(-0.85, 0, 0.2, 0.85, 0.07, 0.56, WHITE), _box(-0.85, 0.68, 0.2, 0.85, 0.75, 0.56, WHITE), _box(-0.85, 0.07, 0.2, -0.77, 0.68, 0.56, WHITE), _box(0.77, 0.07, 0.2, 0.85, 0.68, 0.56, WHITE)),
                    ((0.0, (_front(0.7, 0.75, 0.55),)),), {"corner": 1.5, "window": 0.2}),
    "washer": Kind("Washing machine", 0.6, 0.6, 0.85, (_rect(-0.3, 0, 0.3, 0.6), _oval(-0.2, 0.1, 0.2, 0.5), _line(-0.3, 0.55, 0.3, 0.55)),
                   (_box(-0.3, 0, 0, 0.3, 0.58, 0.85, WHITE), _box(-0.17, 0.58, 0.25, 0.17, 0.6, 0.6, BLACK), _box(-0.28, 0.58, 0.72, 0.28, 0.59, 0.82, STEEL)), ((0.0, (_front(0.6, 0.6, 0.6),)),), {"corner": 0.8}),
    "sauna bench": Kind("Sauna bench", 1.5, 0.6, 0.9, (_rect(-0.75, 0, 0.75, 0.6), *(_line(-0.75, y, 0.75, y) for y in (0.12, 0.24, 0.36, 0.48))),
                        (*(_box(-0.75, y, 0.84, 0.75, y + 0.1, 0.88, PALE) for y in (0.0, 0.12, 0.24, 0.36, 0.48)), *_legs(-0.75, 0, 0.75, 0.58, 0.84, PALE)), likes={"corner": 1.0}),
    "sauna stove": Kind("Sauna stove", 0.42, 0.42, 0.8, (_rect(-0.21, 0, 0.21, 0.42), _oval(-0.14, 0.07, 0.14, 0.35)), (_box(-0.21, 0, 0, 0.21, 0.42, 0.7, BLACK), _tube(-0.16, 0.05, 0.7, 0.16, 0.37, 0.8, STEEL)), likes={"corner": 1.0}),
    # -------------------------------------------------------------------------------------------- storage, hall, garage
    "clothes rail": Kind("Clothes rail", 0.6, 0.55, 2.0, (_rect(-0.3, 0, 0.3, 0.55), _line(-0.3, 0.28, 0.3, 0.28), *(_line(x, 0.1, x, 0.46) for x in (-0.2, 0.0, 0.2))),
                         (_box(-0.3, 0, 1.75, 0.3, 0.45, 1.78, PALE), _box(-0.3, 0.26, 1.6, 0.3, 0.29, 1.63, STEEL), *(_box(x - 0.05, 0.08, 0.75, x + 0.05, 0.46, 1.58, c) for x, c in ((-0.2, BLUE), (0.0, CLOTH), (0.2, GREEN))), _box(-0.3, 0, 0.12, 0.3, 0.4, 0.15, PALE)),
                         likes={"window": -9.0, "corner": 0.5}),
    "shelves": Kind("Shelves", 0.6, 0.35, 1.9, (_rect(-0.3, 0, 0.3, 0.35), _line(-0.3, 0, 0.3, 0.35)),
                    (*(_box(-0.3, 0, z, 0.3, 0.35, z + 0.03, PALE) for z in (0.1, 0.55, 1.0, 1.45, 1.87)), *_legs(-0.3, 0, 0.3, 0.35, 1.9, STEEL, 0.03), _box(-0.24, 0.04, 0.58, 0.06, 0.32, 0.82, CLOTH), _box(-0.05, 0.05, 1.03, 0.24, 0.31, 1.25, WOOD)),
                    likes={"window": -9.0, "corner": 0.5}),
    "shoe cabinet": Kind("Shoe cabinet", 0.9, 0.32, 0.9, (_rect(-0.45, 0, 0.45, 0.32), _line(0, 0, 0, 0.32)), (_box(-0.45, 0, 0, 0.45, 0.32, 0.9, PALE), _box(-0.44, 0.32, 0.03, -0.01, 0.33, 0.87, WHITE), _box(0.01, 0.32, 0.03, 0.44, 0.33, 0.87, WHITE)),
                         ((0.0, (_front(0.9, 0.32, 0.6),)),), {"corner": 0.6, "far": -0.4}),
    "car": Kind("Car", 1.8, 4.4, 1.45, (_rect(-0.9, 0, 0.9, 4.4, 0.35), _rect(-0.74, 1.15, 0.74, 3.55, 0.2), _line(-0.62, 1.75, 0.62, 1.75), _line(-0.62, 3.2, 0.62, 3.2)),
                (_box(-0.88, 0.05, 0.25, 0.88, 4.35, 0.8, BLUE), _box(-0.74, 1.2, 0.8, 0.74, 3.5, 1.4, CLEAR), _box(-0.76, 1.6, 1.4, 0.76, 3.2, 1.45, BLUE), *(_box(x, y, 0, x + 0.2, y + 0.62, 0.62, BLACK) for x in (-0.9, 0.7) for y in (0.55, 3.2))),
                ((0.0, ((0.9, 1.2, 1.5, 3.2),)), (0.0, ((-1.5, 1.2, -0.9, 3.2),)))),
}
ALPHA = {CLEAR: 0.45}
