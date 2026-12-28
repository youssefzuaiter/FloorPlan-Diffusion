"""A sheet to print: the plan at a real scale with its measurements and a room list, as a PDF of lines and letters.

1:100 on A4 when the home fits, else 1:100 on A3, else 1:200 on A4. The PDF is written here directly: a plan only needs lines,
filled shapes and one of the fonts every PDF reader has."""

from __future__ import annotations

import math
import zlib
from datetime import date
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon

from src.v2.export import plan_shapes
from src.v2.furniture import KINDS

PT = 72 / 25.4  # points per millimetre
PAPER = {"A4": (297.0, 210.0), "A3": (420.0, 297.0)}
SCALES = ((100, "A4"), (100, "A3"), (200, "A4"))
EDGE, LIST, FOOT = 8.0, 72.0, 17.0      # mm: margin of the paper, width of the room list, height of the title block
LEFT, BELOW, REST = 19.0, 19.0, 9.0     # mm around the plan, for its measurements
GREY, DARK = 0.45, 0.12
# widths of the letters of Helvetica from " " to "~", in thousandths of the font size
WIDE = dict(zip(map(chr, range(32, 127)), (
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, *[556] * 10, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500,
    667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833,
    556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584))) | {"²": 333, "×": 584}


def text_width(text: str, size: float) -> float:
    """In the unit of `size`. The bold letters are a little wider, so nothing may depend on this exactly."""
    return sum(WIDE.get(c, 600) for c in text) * size / 1000


class _Page:
    """Drawing commands in millimetres from the lower left corner of the paper."""

    def __init__(self, wide: float, high: float):
        self.size, self.ops = (wide, high), ["1 J 1 j"]

    def _ink(self, width: float, grey: float, fill: float | None) -> None:
        self.ops.append(f"{width * PT:.3f} w {grey:.2f} G" + (f" {fill:.2f} g" if fill is not None else ""))

    def shape(self, rings: list, width: float = 0.18, grey: float = DARK, fill: float | None = None, closed: bool = True, stroke: bool = True) -> None:
        self._ink(width, grey, fill)
        for ring in rings:
            self.ops.append(" ".join(f"{x * PT:.2f} {y * PT:.2f} {'l' if k else 'm'}" for k, (x, y) in enumerate(ring)) + (" h" if closed else ""))
        self.ops.append(("B*" if stroke else "f*") if fill is not None else "S")

    def line(self, a, b, width: float = 0.18, grey: float = DARK) -> None:
        self.shape([[a, b]], width, grey, closed=False)

    def curve(self, start, pieces: list, width: float = 0.13, grey: float = GREY, fill: float | None = None) -> None:
        """`pieces`: end points (straight), or (control, control, end)."""
        self._ink(width, grey, fill)
        p = lambda q: f"{q[0] * PT:.2f} {q[1] * PT:.2f}"
        self.ops.append(f"{p(start)} m " + " ".join(f"{p(q[0])} {p(q[1])} {p(q[2])} c" if isinstance(q, tuple) else f"{p(q)} l" for q in pieces) + (" b" if fill is not None else " S"))

    def text(self, at, text: str, size: float, bold: bool = False, align: float = 0.0, upright: bool = False, grey: float = DARK) -> None:
        """`size` in points. `align`: 0 = starts at the point, 0.5 = its middle is there, 1 = ends there. `upright`: reads from below."""
        back = align * text_width(text, size) / PT
        x, y = (at[0], at[1] - back) if upright else (at[0] - back, at[1])
        said = text.encode("cp1252", "replace").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)").decode("latin-1")
        turn = "0 1 -1 0" if upright else "1 0 0 1"
        self.ops.append(f"BT {grey:.2f} g /{'B' if bold else 'R'} {size:.2f} Tf {turn} {x * PT:.2f} {y * PT:.2f} Tm ({said}) Tj ET")

    def save(self, path: Path, title: str) -> Path:
        body = zlib.compress("\n".join(self.ops).encode("latin-1"))
        font = lambda name: f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding >>".encode()
        w, h = (v * PT for v in self.size)
        parts = [b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                 f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.2f} {h:.2f}] /Contents 4 0 R /Resources << /Font << /R 5 0 R /B 6 0 R >> >> >>".encode(),
                 f"<< /Length {len(body)} /Filter /FlateDecode >>\nstream\n".encode() + body + b"\nendstream", font("Helvetica"), font("Helvetica-Bold"), f"<< /Title ({title}) >>".encode()]
        out, starts = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n", []
        for k, part in enumerate(parts, 1):
            starts.append(len(out))
            out += f"{k} 0 obj\n".encode() + part + b"\nendobj\n"
        table = f"xref\n0 {len(parts) + 1}\n0000000000 65535 f \n" + "".join(f"{s:010d} 00000 n \n" for s in starts)
        path.write_bytes(out + table.encode() + f"trailer << /Size {len(parts) + 1} /Root 1 0 R /Info {len(parts)} 0 R >>\nstartxref\n{len(out)}\n%%EOF\n".encode())
        return path


def scale_for(wide: float, high: float) -> tuple[int, str]:
    """The scale and the paper for a building of this many metres."""
    for scale, paper in SCALES:
        w, h = PAPER[paper]
        if wide * 1000 / scale <= w - 2 * EDGE - LIST - LEFT - REST and high * 1000 / scale <= h - 2 * EDGE - FOOT - BELOW - REST:
            return scale, paper
    return SCALES[-1]


def _measure(page: _Page, a, b, text: str, size: float = 7.5) -> None:
    """A dimension line with slashes at its ends; the length stands above it, or left of it when it runs up."""
    page.line(a, b, 0.13)
    for x, y in (a, b):
        page.line((x - 0.9, y - 0.9), (x + 0.9, y + 0.9), 0.25)
    up, mid = abs(a[0] - b[0]) < 0.01, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    page.text((mid[0] - 0.9, mid[1]) if up else (mid[0], mid[1] + 0.9), text, size, align=0.5, upright=up)


def _symbol(page: _Page, kind: str, back, turn: float, at, mm: float) -> None:
    """A piece of furniture: the lines of src/v2/furniture.py, turned and put in its place."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    p = lambda x, y: at((back[0] + x * c + y * s, back[1] + x * s - y * c))  # its own y runs from the wall into the room
    k = 0.5523
    for shape, x0, y0, x1, y1, *more in KINDS[kind].lines:
        if shape == "line":
            page.line(p(x0, y0), p(x1, y1), 0.1, GREY)
            continue
        (x0, x1), (y0, y1) = sorted((x0, x1)), sorted((y0, y1))
        r = (x1 - x0) / 2, (y1 - y0) / 2
        if shape != "oval":
            r = (min(more[0], *r),) * 2
        rx, ry = r
        bends = [((x1 - rx, y0), (x1, y0 + ry), (rx * k, 0), (0, -ry * k)), ((x1, y1 - ry), (x1 - rx, y1), (0, ry * k), (rx * k, 0)),
                 ((x0 + rx, y1), (x0, y1 - ry), (-rx * k, 0), (0, ry * k)), ((x0, y0 + ry), (x0 + rx, y0), (0, -ry * k), (-rx * k, 0))]
        pieces = []
        for a, b, u, v in bends:
            pieces += [list(p(*a)), (p(a[0] + u[0], a[1] + u[1]), p(b[0] + v[0], b[1] + v[1]), p(*b))]
        page.curve(p(x0 + rx, y0), pieces, 0.1, GREY, fill=1.0)


def save_pdf(plan: dict, groups: list[int], path: Path, furniture: list | None = None, facts: list[tuple[str, str]] = (), day: date | None = None) -> Path:
    s = plan_shapes(plan, groups, furniture)
    outer = [Polygon(part[0]) for part in s["outer"]]
    wide, high = np.max([p for part in s["outer"] for p in part[0]], 0)
    scale, paper = scale_for(wide, high)
    mm, (w, h) = 1000 / scale, PAPER[paper]
    page = _Page(w, h)
    room_w, room_h = w - 2 * EDGE - LIST, h - 2 * EDGE - FOOT
    left = EDGE + LEFT + (room_w - LEFT - REST - wide * mm) / 2
    low = EDGE + FOOT + BELOW + (room_h - BELOW - REST - high * mm) / 2
    at = lambda q: (left + q[0] * mm, low + q[1] * mm)
    put = lambda rings: [[at(q) for q in ring] for ring in rings]

    for f in s["furniture"]:
        _symbol(page, f["kind"], f["back"], f["turn"], at, mm)
    for part in s["walls"]:
        page.shape(put(part), 0.1, DARK, fill=DARK)
    for x in s["windows"]:
        for part in x["box"]:
            page.shape(put(part), 0.13, DARK, fill=1.0)
        (x0, y0), (x1, y1) = np.min(x["box"][0][0], 0), np.max(x["box"][0][0], 0)
        page.line(*((at((x0, (y0 + y1) / 2)), at((x1, (y0 + y1) / 2))) if x1 - x0 > y1 - y0 else (at(((x0 + x1) / 2, y0)), at(((x0 + x1) / 2, y1)))), 0.13)
    for x in s["gates"]:
        for part in x["box"]:
            page.shape(put(part), 0.13, DARK, fill=1.0)
        (x0, y0), (x1, y1) = np.min(x["box"][0][0], 0), np.max(x["box"][0][0], 0)
        for t in (0.25, 0.5, 0.75):
            page.line(*((at((x0, y0 + t * (y1 - y0))), at((x1, y0 + t * (y1 - y0)))) if x1 - x0 > y1 - y0 else (at((x0 + t * (x1 - x0), y0)), at((x0 + t * (x1 - x0), y1)))), 0.1)
    for d in s["doors"]:
        hinge, shut, wide_open = (np.array(at(d[k])) for k in ("hinge", "shut", "open"))
        page.line(hinge, wide_open, 0.3)
        page.curve(shut, [(shut + 0.5523 * (wide_open - hinge), wide_open + 0.5523 * (shut - hinge), wide_open)], 0.13, DARK)
    for r in s["rooms"]:  # the letters are as high as in the CAD drawing, but never too small to read
        size = max(4.4, r["high"] * mm * PT * 1.35)
        (x, y), half = at(r["middle"]), text_width(r["name"], size) / PT / 2 + 0.6
        (x0, _), (x1, _) = (at(f(r["shape"][0][0], axis=0)) for f in (np.min, np.max))
        x = min(max(x, x0 + half), x1 - half) if x1 - x0 > 2 * half else (x0 + x1) / 2
        page.text((x, y + 0.5), r["name"], size, align=0.5)
        page.text((x, y + 0.2 - size / PT), f"{r['area']:.1f} m²", size * 0.92, align=0.5, grey=0.3)

    _measure(page, at((0, 0))[:1] + (low - 13,), at((wide, 0))[:1] + (low - 13,), f"{wide:.2f} m", 9)
    _measure(page, (left - 13, low), (left - 13, low + high * mm), f"{high:.2f} m", 9)
    for p in outer:  # every longer piece of the outside, except whole sides
        c = np.array(p.exterior.coords)
        for a, b in zip(c, c[1:]):
            long, u = float(np.hypot(*(b - a))), (b - a) / max(np.hypot(*(b - a)), 1e-9)
            out = np.array([u[1], -u[0]]) * (1 if p.exterior.is_ccw else -1) * 5 / mm
            if long < 0.9 or long > (wide if abs(u[0]) > 0.5 else high) - 0.01 or any(LineString([a + out, b + out]).distance(q) < 3 / mm for q in outer):
                continue
            (a, b) = sorted((tuple(a + out), tuple(b + out)))
            _measure(page, at(a), at(b), f"{long:.2f}", 6.5)

    # the frame, the room list and the title block
    page.shape([[(EDGE, EDGE), (w - EDGE, EDGE), (w - EDGE, h - EDGE), (EDGE, h - EDGE)]], 0.5)
    page.line((EDGE, EDGE + FOOT), (w - EDGE, EDGE + FOOT), 0.5)
    x, right, y = w - EDGE - LIST, w - EDGE - 4, h - EDGE - 8
    page.line((x, EDGE + FOOT), (x, h - EDGE), 0.5)
    page.text((x + 4, y), "Rooms", 12, bold=True)
    page.text((right, y), "width × depth", 7, align=1, grey=0.35)
    step, odd = min(6.6, (h - 2 * EDGE - FOOT - 46) / max(len(s["rooms"]), 1)), False
    for r in sorted(s["rooms"], key=lambda r: -r["area"]):
        y -= step
        shape = Polygon(r["shape"][0][0])
        x0, y0, x1, y1 = shape.bounds
        corner = shape.area < 0.98 * (x1 - x0) * (y1 - y0)
        odd |= corner
        page.text((x + 4, y), r["name"], 8.5)
        page.text((x + 43, y), f"{r['area']:.1f} m²", 8.5, bold=True, align=1)
        page.text((right, y), f"{x1 - x0:.2f} × {y1 - y0:.2f}{' *' if corner else ''}", 8, align=1, grey=0.3)
        page.line((x + 4, y - step * 0.32), (right, y - step * 0.32), 0.08, 0.7)
    if odd:
        page.text((x + 4, y - step), "* not a rectangle: its widest and deepest part", 6.5, grey=0.35)
    y = EDGE + FOOT + 21
    page.text((x + 4, y), "Print at 100 % (actual size).", 7.5)
    page.text((x + 4, y - 4), f"This line is then exactly 50 mm long, or {50 / mm:.0f} m in the plan:", 6.5, grey=0.3)
    page.line((x + 4, y - 9), (x + 54, y - 9), 0.35)
    for k in range(6):
        page.line((x + 4 + 10 * k, y - 10), (x + 4 + 10 * k, y - 8), 0.25)
    page.text((x + 4, y - 15.5), "Drawn by a computer as a first idea. Not for building.", 6.5, grey=0.3)
    day = day or date.today()
    cells = [("Scale", f"1:{scale} on {paper}"), ("Outside", f"{wide:.2f} × {high:.2f} m"), *facts, ("Date", f"{day.day} {day:%B %Y}")]
    each = (w - 2 * EDGE) / len(cells)
    for k, (name, value) in enumerate(cells):
        if k:
            page.line((EDGE + k * each, EDGE), (EDGE + k * each, EDGE + FOOT), 0.5)
        page.text((EDGE + k * each + 4, EDGE + FOOT - 6), name, 7.5, grey=0.35)
        page.text((EDGE + k * each + 4, EDGE + 4.5), value, 11.5, bold=True)
    return page.save(Path(path), "Floor plan")
