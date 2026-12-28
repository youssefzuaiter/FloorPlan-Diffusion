"""A finished plan as a CAD drawing (.dxf, for AutoCAD and most other CAD programs) and as a Blender file (.blend).

The DXF is in millimetres, at real size, with one layer per kind of thing, doors, windows and furniture as blocks, and real dimensions.
The .blend is made by Blender itself (src/v2/blender_scene.py), so it needs Blender on this computer. In a plan the y axis
points down; in both files it points up, so nothing is mirrored.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import ezdxf
import numpy as np
import shapely
from ezdxf.enums import MTextEntityAlignment
from shapely.geometry import Polygon, box
from shapely.ops import polylabel, unary_union

from src.v2.data import GROUPS
from src.v2.doors import hang
from src.v2.draw import free_spot, room_names
from src.v2.furniture import ALPHA, KINDS
from src.v2.mesh import CEILING_HEIGHT_M, FLOOR, OPENING_HEIGHT_M, SILL_M, _pane

THIN = 0.002  # rounding can leave a wall of almost no width across a door opening
LAYERS = {"WALLS": 7, "WALL FILL": 252, "DOORS": 30, "GARAGE DOORS": 32, "WINDOWS": 5, "ROOMS": 8, "ROOM NAMES": 3, "DIMENSIONS": 1, "FURNITURE": 9}  # AutoCAD colour numbers
CAD_PROGRAMS = ("AutoCAD", "DraftSight", "BricsCAD", "QCAD", "LibreCAD", "FreeCAD")


def plan_shapes(plan: dict, groups: list[int], furniture: list | None = None) -> dict:
    """Everything the two files need, as plain numbers in metres: y up, the lower left corner of the building at (0, 0)."""
    x0, _, _, y1 = plan["outer"].bounds
    at = lambda c: (np.atleast_2d(np.asarray(c, float))[:, :2] * [1, -1] + [-x0, y1]).round(4)
    rings = lambda g: [[at(r.coords)[:-1].tolist() for r in (p.exterior, *p.interiors)] for p in getattr(g, "geoms", [g]) if p.area > 1e-6]
    gates = [g["box"] for g in plan.get("gates", [])]
    openings = plan["doors"] + plan["entrances"]
    windows = [w["box"] for w in plan["windows"]]
    walls = plan["outer"].difference(unary_union(plan["rooms"] + windows + gates + [o["box"] for o in openings]))
    walls = shapely.simplify(walls.buffer(-THIN, join_style="mitre").buffer(THIN, join_style="mitre"), 0)
    hung = hang(plan)
    doors = [{"box": rings(o["box"]), "hinge": at(h)[0].tolist(), "shut": at(s)[0].tolist(), "open": at(w)[0].tolist(), "front": "room" in o} for o, h, s, w in hung]
    names = plan.get("names") or room_names(groups, plan)
    swings = unary_union([Polygon([h, s, s + w - h, w]) for _, h, s, w in hung])

    def label(i: int) -> tuple[float, Polygon]:
        """How high the letters of a room name are, and where it stands: on the free floor when there is furniture."""
        room, n = plan["rooms"][i], max(len(names[i]), 8)
        middle = polylabel(room, 0.05)
        high = min(0.18, 1.5 * 2 * room.exterior.distance(middle) / max(len(names[i]), 6))
        pieces = [box(*f.box) for f in furniture or [] if f.room == i]
        sizes = [h for h in (0.18, 0.15, 0.12, 0.1) if h <= high + 0.001]
        for where in (room.difference(unary_union([*pieces, swings])), room.difference(unary_union(pieces))) if pieces else ():
            if found := free_spot(where, [(0.36 * h * n, 1.5 * h) for h in sizes]):
                return sizes[found[0]], found[1]
        return high, middle

    labels = [label(i) for i in range(len(names))]
    return {"walls": rings(walls), "outer": rings(plan["outer"]), "doors": doors, "openings": [rings(o["box"]) for o in openings if o.get("open")],
            "gates": [{"box": rings(g), "pane": rings(_pane(g))} for g in gates], "windows": [{"box": rings(w), "pane": rings(_pane(w))} for w in windows],
            "rooms": [{"name": n, "area": round(r.area, 1), "color": FLOOR[GROUPS[g]], "shape": rings(r), "middle": at(m.coords[0])[0].tolist(), "high": round(high, 3)}
                      for n, r, g, (high, m) in zip(names, plan["rooms"], groups, labels)],
            "furniture": [{"name": i.of.name, "kind": i.kind, "back": at((i.x, i.y))[0].tolist(), "turn": round(float(np.degrees(np.arctan2(i.nx, i.ny)))) % 360,
                           "parts": [[s, *np.min(c, 0).tolist(), z0, *np.max(c, 0).tolist(), z1, color, ALPHA.get(color, 1.0)]
                                     for s, a, b, z0, d, e, z1, color in i.of.parts for c in (at([i.at(a, b), i.at(d, e)]),)]} for i in furniture or []],
            "heights": {"ceiling": CEILING_HEIGHT_M, "opening": OPENING_HEIGHT_M, "sill": SILL_M}}


def _symbol(block, lines: tuple) -> None:
    """A piece of furniture as a CAD block in millimetres: its back in the middle at the origin, its front towards -y (down)."""
    for shape, *c in lines:
        x0, y0, x1, y1 = (v * 1000 for v in (c[0], -c[1], c[2], -c[3]))
        if shape == "line":
            block.add_line((x0, y0), (x1, y1), {"layer": "0"})
        elif shape == "oval":
            w, h = abs(x1 - x0) / 2, abs(y1 - y0) / 2
            block.add_ellipse(((x0 + x1) / 2, (y0 + y1) / 2), (w, 0) if w >= h else (0, h), min(w, h) / max(w, h), dxfattribs={"layer": "0"})
        else:
            r, (low, high), bow = min(c[4] * 1000, abs(x1 - x0) / 2, abs(y1 - y0) / 2), sorted((y0, y1)), math.tan(math.pi / 8)
            corners = [(x0 + r, low, 0), (x1 - r, low, bow), (x1, low + r, 0), (x1, high - r, bow), (x1 - r, high, 0), (x0 + r, high, bow), (x0, high - r, 0), (x0, low + r, bow)]
            block.add_lwpolyline(corners if r else [(x0, low, 0), (x1, low, 0), (x1, high, 0), (x0, high, 0)], format="xyb", close=True, dxfattribs={"layer": "0"})


def save_dxf(plan: dict, groups: list[int], path: Path, furniture: list | None = None) -> Path:
    s = plan_shapes(plan, groups, furniture)
    doc = ezdxf.new("R2010", units=ezdxf.units.MM)
    doc.styles.add("PLAN", font="arial.ttf")
    msp, mm = doc.modelspace(), lambda c: (np.asarray(c) * 1000).round(1).tolist()
    for name, color in LAYERS.items():
        doc.layers.add(name, color=color, lineweight=50 if name == "WALLS" else 18)
    for name in ("DOOR", "FRONT DOOR"):  # one unit wide: hinge at the origin, shut along x, opening towards y
        block = doc.blocks.new(name)
        block.add_line((0, 0), (0, 1), {"layer": "0"})
        block.add_arc((0, 0), 1, 0, 90, dxfattribs={"layer": "0"})
    window = doc.blocks.new("WINDOW")  # one by one unit, middle of the left side at the origin
    window.add_lwpolyline([(0, -.5), (1, -.5), (1, .5), (0, .5)], close=True, dxfattribs={"layer": "0"})
    window.add_line((0, 0), (1, 0), {"layer": "0"})
    gate = doc.blocks.new("GARAGE DOOR")  # the same, with three lines
    gate.add_lwpolyline([(0, -.5), (1, -.5), (1, .5), (0, .5)], close=True, dxfattribs={"layer": "0"})
    for y in (-.25, 0, .25):
        gate.add_line((0, y), (1, y), {"layer": "0"})

    for part in s["walls"]:
        fill = msp.add_hatch(color=ezdxf.const.BYLAYER, dxfattribs={"layer": "WALL FILL"})
        for k, ring in enumerate(part):
            msp.add_lwpolyline(mm(ring), close=True, dxfattribs={"layer": "WALLS"})
            fill.paths.add_polyline_path(mm(ring), is_closed=True, flags=ezdxf.const.BOUNDARY_PATH_EXTERNAL if k == 0 else ezdxf.const.BOUNDARY_PATH_OUTERMOST)
    for d in s["doors"]:
        hinge, shut, wide = (np.array(d[k]) for k in ("hinge", "shut", "open"))
        a, b = shut - hinge, wide - hinge
        size = np.linalg.norm(a) * 1000
        side = 1 if a[0] * b[1] - a[1] * b[0] > 0 else -1
        msp.add_blockref("FRONT DOOR" if d["front"] else "DOOR", mm(hinge), {"layer": "DOORS", "xscale": size, "yscale": side * size,
                                                                                "rotation": np.degrees(np.arctan2(a[1], a[0]))})
    for block, layer, w in [("WINDOW", "WINDOWS", w) for w in s["windows"]] + [("GARAGE DOOR", "GARAGE DOORS", g) for g in s["gates"]]:
        (x0, y0), (x1, y1) = np.min(w["box"][0][0], 0), np.max(w["box"][0][0], 0)
        flat = x1 - x0 > y1 - y0
        msp.add_blockref(block, mm((x0, (y0 + y1) / 2) if flat else ((x0 + x1) / 2, y0)),
                         {"layer": layer, "xscale": 1000 * (x1 - x0 if flat else y1 - y0), "yscale": 1000 * (y1 - y0 if flat else x1 - x0), "rotation": 0 if flat else 90})
    for r in s["rooms"]:
        msp.add_lwpolyline(mm(r["shape"][0][0]), close=True, dxfattribs={"layer": "ROOMS"})
        msp.add_mtext(f"{r['name']}\n{r['area']:.1f} m²", {"layer": "ROOM NAMES", "char_height": round(1000 * r["high"]), "style": "PLAN"}
                      ).set_location(mm(r["middle"]), attachment_point=MTextEntityAlignment.MIDDLE_CENTER)
    for f in s["furniture"]:
        if (name := f["kind"].upper()) not in doc.blocks:
            _symbol(doc.blocks.new(name), KINDS[f["kind"]].lines)
        msp.add_blockref(name, mm(f["back"]), {"layer": "FURNITURE", "rotation": f["turn"]})
    w, h = np.max([p for part in s["outer"] for p in part[0]], 0) * 1000
    look = {"dimtxsty": "PLAN", "dimtxt": 180, "dimtsz": 90, "dimexe": 80, "dimexo": 100, "dimgap": 60, "dimscale": 1, "dimlfac": 1, "dimdec": 0, "dimtad": 1, "dimclrt": 256, "dimclrd": 256, "dimclre": 256}
    msp.add_linear_dim(base=(0, -900), p1=(0, 0), p2=(w, 0), dimstyle="Standard", override=look, dxfattribs={"layer": "DIMENSIONS"}).render()
    msp.add_linear_dim(base=(-900, 0), p1=(0, 0), p2=(0, h), angle=90, dimstyle="Standard", override=look, dxfattribs={"layer": "DIMENSIONS"}).render()
    wide, high = w + 1300, h + 1300  # with the dimensions on the left and below
    doc.set_modelspace_vport(height=1.15 * max(high, wide / 1.6), center=((w - 1000) / 2, (h - 1000) / 2))
    doc.viewports.get("*Active")[0].dxf.aspect_ratio = 1.6  # about the shape of a CAD window
    doc.saveas(path)
    return path


# ------------------------------------------------------------------------------------------- other programs on this computer
def blender_program() -> str | None:
    mac = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    return shutil.which("blender") or (str(mac) if mac.exists() else None)


def cad_program(folders=("/Applications", "~/Applications")) -> str | None:
    """Path of a CAD program on this Mac, AutoCAD first, the newest version. AutoCAD sits in a folder of its own, next to
    tools such as "AutoCAD Plot Style Editor 2026", so only a version may follow the name."""
    apps = [p for f in folders for deep in ("*.app", "*/*.app", "*/*/*.app") for p in Path(f).expanduser().glob(deep) if ".app/" not in str(p)]
    for name in CAD_PROGRAMS:
        if found := [p for p in apps if re.fullmatch(rf"{name}( LT)?([ -]?[\d.]+)?", p.stem)]:
            return str(max(found, key=lambda p: p.stem))
    return None


def save_blend(plan: dict, groups: list[int], path: Path, blender: str | None = None, furniture: list | None = None) -> Path:
    blender = blender or blender_program()
    if blender is None:
        raise RuntimeError("Blender is not installed on this computer")
    with tempfile.TemporaryDirectory() as tmp:
        shapes = Path(tmp) / "plan.json"
        shapes.write_text(json.dumps(plan_shapes(plan, groups, furniture)))
        run = subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(Path(__file__).with_name("blender_scene.py")),
                              "--", str(shapes), str(Path(path).resolve())], capture_output=True, text=True, timeout=120)
    if run.returncode or not Path(path).exists():
        raise RuntimeError(f"Blender could not make the file: {(run.stderr or run.stdout).strip()[-300:]}")
    return Path(path)


def open_with(program: str, path: Path) -> None:
    """Opens a file in a program on this Mac (the computer the app runs on)."""
    app = next((str(p) for p in (Path(program), *Path(program).parents) if p.suffix == ".app"), program)
    subprocess.run(["open", "-a", app, str(path)], check=True, timeout=30)
