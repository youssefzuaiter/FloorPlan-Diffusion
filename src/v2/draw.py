"""Draw a finished plan as an architect-style image: walls, door swings, windows, floors, furniture, room names and areas,
dimensions, scale bar."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polylabel, unary_union

from src.v2.data import GROUPS

LABEL = {"other": "Room", "living": "Living room", "bedroom": "Bedroom", "kitchen": "Kitchen", "dining": "Dining room",
         "bath": "Bathroom", "entry": "Hall", "closet": "Closet", "storage": "Storage", "utility": "Utility room", "garage": "Garage"}
# Rooms to live in are warm, rooms to sleep in blue, wet rooms green, halls stay paper so the way through the home stands out.
TINT = {"other": "#ececea", "living": "#f7e6bd", "bedroom": "#d2e2ed", "kitchen": "#f5cfb3", "dining": "#f3e3a6",
        "bath": "#c3e3db", "entry": "#f8f8f4", "closet": "#dcd8e6", "storage": "#e0d7c9", "utility": "#d8e0c4", "garage": "#d8dcde"}
PLANKS, TILES = ("living", "bedroom", "dining"), {"bath": 0.3, "kitchen": 0.6, "utility": 0.6}  # floors: boards, or tiles of this size in metres
WALL, INK, SOFT, GLASS, ENTRY = "#20302b", "#1d2b27", "#55675f", "#5fa9d8", "#c8371f"
PIECE, EDGE = "#fdfcf9", "#75857d"  # furniture: filling and lines
SIZE, OVER, MARGIN = 1400, 2, 0.9  # long side in pixels, supersampling, metres around the plan
BELOW, DIM = 0.5, 0.5              # metres: extra room for the scale bar, distance of a dimension line from the building


TOILET, TOILET_M2 = "Toilet", 2.0
# Rooms of a home that have a more exact name in the data. The first room of each kind always keeps the plain name.
EXACT = {"living": {"Office": "Office", "Library": "Library", "Den": "Family room", "RecreationRoom": "Family room", "ExerciseRoom": "Gym"},
         "bath": {"Sauna": "Sauna"}, "closet": {"DressingRoom": "Walk-in closet"}, "utility": {"TechnicalRoom": "Technical room"}}


def room_names(groups: list[int], plan: dict | None = None, types: list[str] | None = None) -> list[str]:
    """What each room is called: 'Bedroom 1', 'Bedroom 2', ... when a name occurs more than once.

    With the plan: the hall behind the front door is the 'Entrance hall' when there is more than one, and the others are
    hallways. With the room types: a second bathroom can be a sauna, a second living room an office, and so on."""
    kind = [GROUPS[g] for g in groups]
    name = [LABEL[k] for k in kind]
    if "bedroom" not in kind and kind.count("living") == 1:  # people sleep in the living room
        name[kind.index("living")] = "Studio" if len(kind) == 1 else "Studio room"
    if plan and kind.count("entry") > 1:
        first = {e["room"] for e in plan["entrances"]}
        name = [("Entrance hall" if i in first else "Hallway") if k == "entry" else n for i, (k, n) in enumerate(zip(kind, name))]
    if plan and kind.count("bath") > 1:
        name = [TOILET if n == "Bathroom" and r is not None and r.area < TOILET_M2 else n for n, r in zip(name, plan["rooms"])]
    if plan and types:
        near: dict[int, set[str]] = {}
        for d in plan["doors"]:
            for a, b in (d["rooms"], d["rooms"][::-1]):
                near.setdefault(a, set()).add(kind[b])
        for k, exact in EXACT.items():
            rooms = [i for i in range(len(kind)) if kind[i] == k]
            special = sorted(exact[t] for t, g in zip(types, kind) if g == k and t in exact)
            if k in ("living", "bath"):  # the one off the hall, and then the largest, is the main one; the rest may be special
                rooms.sort(key=lambda i: ("entry" in near.get(i, ()), plan["rooms"][i].area))
                rooms = rooms[:-1]
            for i, n in zip(rooms, special):
                name[i] = n
    total, seen, out = Counter(name), Counter(), []
    for n in name:
        seen[n] += 1
        out.append(n + (f" {seen[n]}" if total[n] > 1 else ""))
    return out


def _swing(door: dict, plan: dict, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hinge, closed leaf end and open leaf end. The door opens into the smaller room if the leaf fits there, else into
    the other one (for an entrance: outwards)."""
    x0, y0, x1, y1 = door["box"].bounds
    mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    along = np.array([1.0, 0.0]) if x1 - x0 > y1 - y0 else np.array([0.0, 1.0])
    depth = min(x1 - x0, y1 - y0) / 2
    around = [plan["rooms"][i] for i in ((door["room"],) if "room" in door else door["rooms"])]
    options = []
    for normal in (along[::-1], -along[::-1]):
        face = mid + normal * depth
        room = next((r for r in around if r.distance(Point(face + normal * 0.05)) < 1e-6), None)
        ends = [face - along * radius / 2, face + along * radius / 2]
        # hinge at the end nearest a corner, so the open leaf rests against a wall
        k = 0 if room is None else min((0, 1), key=lambda k: room.contains(Point(ends[k] + (2 * k - 1) * along * 0.25 + normal * 0.05)))
        leaf = Polygon([ends[0], ends[1], ends[1] + normal * radius, ends[0] + normal * radius])
        fits = room is not None and leaf.difference(room).area < 0.05 * leaf.area
        options.append((not fits, room is not None, room.area if room is not None else 0, (ends[k], ends[1 - k], ends[k] + normal * radius)))
    return min(options, key=lambda o: o[:3])[3]


def _label(name: str, area: float | None, size: int, halo: int = 0) -> Image.Image:
    """The room name, with its area below it, on a transparent background. The small raised 2 is drawn separately,
    because Pillow's built-in font has no such character. `halo`: a light border around the letters, in pixels."""
    font, small = ImageFont.load_default(size), ImageFont.load_default(max(8, round(size * 0.62)))
    pen = ImageDraw.Draw(Image.new("L", (1, 1)))
    rows = [(name, "", INK)] + ([(f"{area:.1f} m", "2", SOFT)] if area is not None else [])
    widths = [pen.textlength(t, font=font) + pen.textlength(u, font=small) for t, u, _ in rows]
    step = round(size * 1.25)
    img = Image.new("RGBA", (int(max(widths)) + 2 + 2 * halo, step * len(rows)), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    for k, ((t, u, color), w) in enumerate(zip(rows, widths)):
        x, y = (img.width - w) / 2, step * (k + 0.5)
        d.text((x, y), t, fill=color, font=font, anchor="lm", stroke_width=halo, stroke_fill=PIECE)
        if u:
            d.text((x + pen.textlength(t, font=font), y - size * 0.28), u, fill=color, font=small, anchor="lm", stroke_width=halo, stroke_fill=PIECE)
    return img


BIG, SMALL = (36, 33, 30, 27, 24), (21, 18, 16)


def _place_label(room: Polygon, busy, name: str, s: float) -> tuple[Image.Image, Point] | None:
    """The largest label that fits: clear of the door swings if possible, upright before sideways, with area before without."""
    clear = room.difference(busy)
    clear = max(getattr(clear, "geoms", [clear]), key=lambda g: g.area) if not clear.is_empty else room
    options = [(where, area, turn, sizes) for sizes in (BIG, SMALL)
               for where, area, turn in ((clear, room.area, False), (room, room.area, False), (clear, room.area, True),
                                         (room, room.area, True), (room, None, False), (room, None, True))]
    for where, area, turn, sizes in options:
        c = polylabel(where, 0.05)
        for size in sizes:
            img = _label(name, area, size * OVER)
            img = img.rotate(90, expand=True) if turn else img
            w, h = img.width / 2 / s + 0.04, img.height / 2 / s
            if where.contains(box(c.x - w, c.y - h, c.x + w, c.y + h)):
                return img, c
    return None


def free_spot(where, sizes: Iterable[tuple[float, float]]) -> tuple[int, Point] | None:
    """The first of these sizes (half width, half height) that fits somewhere in an area: which one, and its place nearest the middle."""
    if where.is_empty:
        return None
    x0, y0, x1, y1 = where.bounds
    at = np.stack([g.ravel() for g in np.meshgrid(np.arange(x0, x1, 0.06), np.arange(y0, y1, 0.06))], 1)
    c = polylabel(max(getattr(where, "geoms", [where]), key=lambda g: g.area), 0.05)
    at = at[np.argsort(np.hypot(at[:, 0] - c.x, at[:, 1] - c.y))]
    shapely.prepare(where)
    for k, (w, h) in enumerate(sizes):
        fits = shapely.covers(where, shapely.box(at[:, 0] - w, at[:, 1] - h, at[:, 0] + w, at[:, 1] + h))
        if fits.any():
            return k, Point(at[fits.argmax()])
    return None


def _place_between(room: Polygon, swings, pieces, name: str, s: float) -> tuple[Image.Image, Point]:
    """The label in a room with furniture: on the free floor, wherever it fits best. In a tiny room it may lie over a door
    swing, and at worst over the furniture, small and with a light border."""
    floor = room.difference(pieces)
    for where, tries in ((floor.difference(swings), [(room.area, t, z) for z in (BIG[2:], SMALL) for t in (False, True)] + [(None, t, SMALL) for t in (False, True)]),
                         (floor, [(room.area, False, SMALL), (None, False, SMALL), (None, True, SMALL)])):
        labels = []

        def sizes_m():  # one after the other: drawing a label takes longer than finding its place
            for area, turn, sizes in tries:
                for size in sizes:
                    labels.append(_label(name, area, size * OVER).rotate(90 * turn, expand=True))
                    yield labels[-1].width / 2 / s + 0.05, labels[-1].height / 2 / s + 0.02

        if found := free_spot(where, sizes_m()):
            return labels[found[0]], found[1]
    return _label(name, None, SMALL[1] * OVER, halo=3 * OVER), polylabel(room, 0.05)


def _swings(plan: dict) -> list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]]:
    """(opening, hinge, closed leaf end, open leaf end) of every door."""
    out = []
    for o in plan["doors"] + plan["entrances"]:
        b = o["box"].bounds
        out.append((o, *_swing(o, plan, max(b[2] - b[0], b[3] - b[1]))))
    return out


def frame(plan: dict, swings: list | None = None) -> tuple[float, float, float, float]:
    """The part of the world the image shows, in metres: left, top, width, height. A door that opens outwards on the side of
    a dimension line pushes that line, and the edge of the image, further out."""
    x0, y0, x1, y1 = plan["outer"].bounds
    ends = np.array([p for _, *points in (swings or _swings(plan)) for p in points])
    left, top = (MARGIN + max(0.0, a - ends[:, k].min()) for k, a in enumerate((x0, y0)))
    return x0 - left, y0 - top, x1 - x0 + left + MARGIN, y1 - y0 + top + MARGIN + BELOW


def _floor(d: ImageDraw.ImageDraw, room: Polygon, kind: str, px, width: int) -> None:
    """Boards along the long side of a room, or tiles, as thin lines a little darker than the floor."""
    if kind not in PLANKS and kind not in TILES:
        return
    x0, y0, x1, y1 = room.bounds
    color = "#" + "".join(f"{round(int(TINT[kind][i:i + 2], 16) * 0.93):02x}" for i in (1, 3, 5))
    step, wide = (0.24, x1 - x0 >= y1 - y0) if kind in PLANKS else (TILES[kind], True)
    lines = [((x0, y), (x1, y)) for y in np.arange(y0 + step, y1, step)] if wide else []
    lines += [((x, y0), (x, y1)) for x in np.arange(x0 + step, x1, step)] if kind in TILES or not wide else []
    if kind in PLANKS:  # the short ends of the boards, shifted from row to row
        a0, a1, b0, b1 = (x0, x1, y0, y1) if wide else (y0, y1, x0, x1)
        for k, b in enumerate(np.arange(b0, b1, step)):
            for a in np.arange(a0 + (0.5, 1.3, 0.9, 1.7)[k % 4], a1, 1.8):
                ends = ((a, b), (a, min(b + step, b1)))
                lines.append(ends if wide else tuple(e[::-1] for e in ends))
    for ln in lines:
        part = LineString(ln).intersection(room)
        for g in getattr(part, "geoms", [part]):
            if g.geom_type == "LineString" and not g.is_empty:
                d.line(px(g.coords), fill=color, width=width)


def _dimension(img: Image.Image, d: ImageDraw.ImageDraw, a, b, text: str, px, s: float, line: int) -> None:
    """A dimension line from a to b with slashes at its ends and its length in the middle."""
    d.line(px([a, b]), fill=SOFT, width=max(1, line // 2))
    for x, y in (a, b):
        d.line(px([(x - 0.11, y + 0.11), (x + 0.11, y - 0.11)]), fill=SOFT, width=line)
    font = ImageFont.load_default(27 * OVER)
    w = int(d.textlength(text, font=font)) + 12 * OVER
    label = Image.new("RGB", (w, 34 * OVER), "white")
    ImageDraw.Draw(label).text((w / 2, 17 * OVER), text, fill=SOFT, font=font, anchor="mm")
    label = label.rotate(90, expand=True) if a[0] == b[0] else label
    x, y = px([((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)])[0]
    img.paste(label, (round(x - label.width / 2), round(y - label.height / 2)))


def _furniture(d: ImageDraw.ImageDraw, items: list, px, s: float, width: int) -> None:
    """The symbols of the pieces, light with thin lines, so that walls and names stay in front."""
    for item in items:
        for shape, *c in item.of.lines:
            if shape == "line":
                d.line(px([item.at(*c[:2]), item.at(*c[2:4])]), fill=EDGE, width=width)
                continue
            x0, y0, x1, y1 = item.rect(*c[:4])
            (a, b), (e, f) = px([(x0, y0), (x1, y1)])
            if shape == "oval":
                d.ellipse((a, b, e, f), fill=PIECE, outline=EDGE, width=width)
            else:
                d.rounded_rectangle((a, b, e, f), radius=c[4] * s, fill=PIECE, outline=EDGE, width=width)


def draw_plan(plan: dict, groups: list[int], furniture: list | None = None) -> Image.Image:
    """`furniture`: the "items" of src/v2/furnish.py."""
    x0, y0, x1, y1 = plan["outer"].bounds
    swings = _swings(plan)
    left, top, wide, high = frame(plan, swings)
    s = SIZE * OVER / max(wide, high)
    w, h = round(wide * s), round(high * s)
    px = lambda c: [((x - left) * s, (y - top) * s) for x, y in np.atleast_2d(np.asarray(c, float))[:, :2]]
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    line = max(2, round(0.025 * s))

    for g in getattr(plan["outer"], "geoms", [plan["outer"]]):
        d.polygon(px(g.exterior.coords), fill=WALL)
    for r, g in zip(plan["rooms"], groups):
        d.polygon(px(r.exterior.coords), fill=TINT[GROUPS[g]])
        _floor(d, r, GROUPS[g], px, max(1, line // 3))
    _furniture(d, furniture or [], px, s, max(2, line // 3))
    for o in plan["doors"] + plan["entrances"]:
        d.polygon(px(o["box"].exterior.coords), fill="white")
    for o in plan["windows"]:
        bx = o["box"].bounds
        d.rectangle(px([bx[:2], bx[2:]])[0] + px([bx[:2], bx[2:]])[1], fill="white", outline=WALL, width=max(1, line // 2))
        wide = bx[2] - bx[0] > bx[3] - bx[1]
        m = [(bx[0], (bx[1] + bx[3]) / 2), (bx[2], (bx[1] + bx[3]) / 2)] if wide else [((bx[0] + bx[2]) / 2, bx[1]), ((bx[0] + bx[2]) / 2, bx[3])]
        d.line(px(m), fill=GLASS, width=line * 2)
    leaves = []
    for o, hinge, shut, opened in swings:
        color = ENTRY if "room" in o else INK
        a0, a1 = (np.arctan2(*(p - hinge)[::-1]) for p in (shut, opened))
        turn = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        r = np.linalg.norm(shut - hinge)
        leaves.append(Polygon([hinge, shut, shut + opened - hinge, opened]))
        arc = [hinge + r * np.array([np.cos(a), np.sin(a)]) for a in a0 + turn * np.linspace(0, 1, 24)]
        d.line(px(arc), fill=color, width=max(1, line // 2))
        d.line(px([hinge, opened]), fill=color, width=line)

    busy = unary_union(leaves)
    for i, (r, name) in enumerate(zip(plan["rooms"], plan.get("names") or room_names(groups, plan))):
        pieces = [box(*f.box) for f in furniture or [] if f.room == i]
        if found := _place_between(r, busy, unary_union(pieces), name, s) if pieces else _place_label(r, busy, name, s):
            label, c = found
            x, y = px([c.x, c.y])[0]
            img.paste(label, (round(x - label.width / 2), round(y - label.height / 2)), label)

    up, side = top + MARGIN - DIM, left + MARGIN - DIM
    _dimension(img, d, (x0, up), (x1, up), f"{x1 - x0:.2f} m", px, s, line)
    _dimension(img, d, (side, y0), (side, y1), f"{y1 - y0:.2f} m", px, s, line)

    metres = 5 if x1 - x0 > 7 else 2
    bar = px([[x0, y1 + 0.75], [x0 + metres, y1 + 0.75]])
    d.line(bar, fill=INK, width=line)
    for p in bar:
        d.line([(p[0], p[1] - 0.1 * s), (p[0], p[1] + 0.1 * s)], fill=INK, width=line)
    d.text((bar[1][0] + 0.15 * s, bar[1][1]), f"{metres} m", fill=INK, font=ImageFont.load_default(27 * OVER), anchor="lm")
    return img.resize((w // OVER, h // OVER), Image.LANCZOS)
