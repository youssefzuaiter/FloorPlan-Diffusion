"""Draw a finished plan as an architect-style image: walls, door swings, windows, room names and areas, scale bar."""

from __future__ import annotations

from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Point, Polygon, box
from shapely.ops import polylabel, unary_union

from src.v2.data import GROUPS

LABEL = {"other": "Room", "living": "Living room", "bedroom": "Bedroom", "kitchen": "Kitchen", "dining": "Dining room",
         "bath": "Bathroom", "entry": "Hall", "closet": "Closet", "storage": "Storage", "utility": "Utility room", "garage": "Garage"}
TINT = {"other": "#ececea", "living": "#fbe6c2", "bedroom": "#d3e5f7", "kitchen": "#fad3c6", "dining": "#fbf0c4",
        "bath": "#cdeee9", "entry": "#ece4f6", "closet": "#ddd3ee", "storage": "#e2d8cb", "utility": "#dbe3c9", "garage": "#d5d9de"}
WALL, INK, GLASS, ENTRY = "#2f3136", "#26282c", "#6db7e8", "#d6453d"
SIZE, OVER, MARGIN = 1000, 2, 0.9  # long side in pixels, supersampling, metres around the plan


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


def _label(name: str, area: float | None, size: int) -> Image.Image:
    """The room name, with its area below it, on a transparent background. The small raised 2 is drawn separately,
    because Pillow's built-in font has no such character."""
    font, small = ImageFont.load_default(size), ImageFont.load_default(max(8, round(size * 0.62)))
    pen = ImageDraw.Draw(Image.new("L", (1, 1)))
    rows = [(name, "", INK)] + ([(f"{area:.1f} m", "2", "#5b5f66")] if area is not None else [])
    widths = [pen.textlength(t, font=font) + pen.textlength(u, font=small) for t, u, _ in rows]
    step = round(size * 1.25)
    img = Image.new("RGBA", (int(max(widths)) + 2, step * len(rows)), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    for k, ((t, u, color), w) in enumerate(zip(rows, widths)):
        x, y = (img.width - w) / 2, step * (k + 0.5)
        d.text((x, y), t, fill=color, font=font, anchor="lm")
        if u:
            d.text((x + pen.textlength(t, font=font), y - size * 0.28), u, fill=color, font=small, anchor="lm")
    return img


def _place_label(room: Polygon, busy, name: str, s: float) -> tuple[Image.Image, Point] | None:
    """The largest label that fits: clear of the door swings if possible, upright before sideways, with area before without."""
    clear = room.difference(busy)
    clear = max(getattr(clear, "geoms", [clear]), key=lambda g: g.area) if not clear.is_empty else room
    options = [(where, area, turn, sizes) for sizes in ((24, 22, 20, 18, 16), (14, 12))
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


def draw_plan(plan: dict, groups: list[int]) -> Image.Image:
    x0, y0, x1, y1 = plan["outer"].bounds
    s = SIZE * OVER / (max(x1 - x0, y1 - y0) + 2 * MARGIN)
    w, h = (int(round((b - a + 2 * MARGIN) * s)) for a, b in ((x0, x1), (y0, y1)))
    h += int(0.5 * s)  # room for the scale bar
    px = lambda c: [((x - x0 + MARGIN) * s, (y - y0 + MARGIN) * s) for x, y in np.atleast_2d(np.asarray(c, float))[:, :2]]
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    line = max(2, round(0.025 * s))

    for g in getattr(plan["outer"], "geoms", [plan["outer"]]):
        d.polygon(px(g.exterior.coords), fill=WALL)
    for r, g in zip(plan["rooms"], groups):
        d.polygon(px(r.exterior.coords), fill=TINT[GROUPS[g]])
    for o in plan["doors"] + plan["entrances"]:
        d.polygon(px(o["box"].exterior.coords), fill="white")
    for o in plan["windows"]:
        bx = o["box"].bounds
        d.rectangle(px([bx[:2], bx[2:]])[0] + px([bx[:2], bx[2:]])[1], fill="white", outline=WALL, width=max(1, line // 2))
        wide = bx[2] - bx[0] > bx[3] - bx[1]
        m = [(bx[0], (bx[1] + bx[3]) / 2), (bx[2], (bx[1] + bx[3]) / 2)] if wide else [((bx[0] + bx[2]) / 2, bx[1]), ((bx[0] + bx[2]) / 2, bx[3])]
        d.line(px(m), fill=GLASS, width=line * 2)
    swings = []
    for o in plan["doors"] + plan["entrances"]:
        b = o["box"].bounds
        hinge, shut, wide = _swing(o, plan, max(b[2] - b[0], b[3] - b[1]))
        color = ENTRY if "room" in o else INK
        a0, a1 = (np.arctan2(*(p - hinge)[::-1]) for p in (shut, wide))
        turn = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        r = np.linalg.norm(shut - hinge)
        swings.append(Polygon([hinge, shut, shut + wide - hinge, wide]))
        arc = [hinge + r * np.array([np.cos(a), np.sin(a)]) for a in a0 + turn * np.linspace(0, 1, 24)]
        d.line(px(arc), fill=color, width=max(1, line // 2))
        d.line(px([hinge, wide]), fill=color, width=line)

    busy = unary_union(swings)
    for r, name in zip(plan["rooms"], plan.get("names") or room_names(groups, plan)):
        if found := _place_label(r, busy, name, s):
            label, c = found
            x, y = px([c.x, c.y])[0]
            img.paste(label, (round(x - label.width / 2), round(y - label.height / 2)), label)

    metres = 5 if x1 - x0 > 7 else 2
    bar = px([[x0, y1 + 0.75], [x0 + metres, y1 + 0.75]])
    d.line(bar, fill=INK, width=line)
    for p in bar:
        d.line([(p[0], p[1] - 0.1 * s), (p[0], p[1] + 0.1 * s)], fill=INK, width=line)
    d.text((bar[1][0] + 0.15 * s, bar[1][1]), f"{metres} m", fill=INK, font=ImageFont.load_default(16 * OVER), anchor="lm")
    return img.resize((w // OVER, h // OVER), Image.LANCZOS)
