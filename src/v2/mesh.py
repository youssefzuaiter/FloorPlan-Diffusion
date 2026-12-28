"""3D model (GLB) of a finished plan: walls 2.8 m high, door heads and window sills, glass, coloured room floors, furniture.

Every outline in a finished plan is right-angled, so each part is split into rectangles and each rectangle becomes a box.
glTF axes: x right, y up, z towards the viewer; z is the plan's downward axis, so the model is not mirrored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
import trimesh
from shapely.ops import unary_union
from trimesh.visual.material import PBRMaterial

from src.utils.mesh_generator import CEILING_HEIGHT_M, OPENING_HEIGHT_M, pixel_rectangles
from src.v2.data import GROUPS

SILL_M, SLAB_M, FLOOR_M, CAP_M = 0.9, 0.12, 0.02, 0.03
FLOOR = {"other": "#cfcfcb", "living": "#efc671", "bedroom": "#93b4c2", "kitchen": "#ea9a70", "dining": "#ead06f", "bath": "#8bbfa9",
         "entry": "#e9ecdc", "closet": "#b3afbf", "storage": "#b9a68c", "utility": "#a3b57b", "garage": "#97a1a8"}


def rectangles(geom) -> list[tuple[float, float, float, float]]:
    """Disjoint rectangles (x0, y0, x1, y1) that cover a right-angled (multi)polygon exactly."""
    if geom.is_empty:
        return []
    c = np.round(shapely.get_coordinates(geom), 4)
    xs, ys = np.unique(c[:, 0]), np.unique(c[:, 1])
    mx, my = np.meshgrid((xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2)
    return [(xs[c0], ys[r0], xs[c1], ys[r1]) for r0, c0, r1, c1 in pixel_rectangles(shapely.contains_xy(geom, mx, my))]


def _solid(parts: list[tuple], color: str, alpha: float = 1.0) -> trimesh.Trimesh | None:
    """Boxes from (geometry, bottom, top) parts, in one material."""
    boxes = []
    for geom, low, high in parts:
        for x0, y0, x1, y1 in rectangles(geom):
            b = trimesh.creation.box((x1 - x0, high - low, y1 - y0))
            b.apply_translation(((x0 + x1) / 2, (low + high) / 2, (y0 + y1) / 2))
            boxes.append(b)
    return _painted(boxes, color, alpha)


def _painted(boxes: list[trimesh.Trimesh], color: str, alpha: float = 1.0) -> trimesh.Trimesh | None:
    if not boxes:
        return None
    m = trimesh.util.concatenate(boxes)
    m.unmerge_vertices()  # flat faces, crisp edges
    # glTF colours are linear, the hex values are sRGB
    rgb = [(int(color[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)]
    m.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(baseColorFactor=[int(255 * v) for v in rgb] + [int(255 * alpha)],
                                                                  metallicFactor=0.0, roughnessFactor=0.9,
                                                                  alphaMode="BLEND" if alpha < 1 else "OPAQUE", doubleSided=True))
    return m


def _pieces(items: list, dx: float, dy: float) -> dict[str, trimesh.Trimesh]:
    """All furniture, one mesh per colour. `dx`, `dy`: how far the plan is moved."""
    from src.v2.furniture import ALPHA  # noqa: PLC0415 (furnish.py needs this module)

    by_color: dict[str, list] = {}
    for item in items:
        for shape, x0, y0, z0, x1, y1, z1, color in item.of.parts:
            a, b, c, d = item.rect(x0, y0, x1, y1)
            size = (c - a, z1 - z0, d - b)
            if shape == "oval":
                part = trimesh.creation.cylinder(radius=0.5, height=1.0, sections=20)
                part.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
                part.apply_scale(size)
            else:
                part = trimesh.creation.box(size)
            part.apply_translation(((a + c) / 2 + dx, FLOOR_M + (z0 + z1) / 2, (b + d) / 2 + dy))
            by_color.setdefault(color, []).append(part)
    return {f"furniture_{k}": _painted(parts, color, ALPHA.get(color, 1.0)) for k, (color, parts) in enumerate(by_color.items())}


def build_scene(plan: dict, groups: list[int], height: float = CEILING_HEIGHT_M, furniture: list | None = None) -> trimesh.Scene:
    x0, y0, x1, y1 = plan["outer"].bounds
    move = lambda g: shapely.affinity.translate(g, -(x0 + x1) / 2, -(y0 + y1) / 2)
    doors = [move(o["box"]) for o in plan["doors"] + plan["entrances"]]
    gates = [move(o["box"]) for o in plan.get("gates", [])]
    windows = [move(o["box"]) for o in plan["windows"]]
    rooms = [move(r) for r in plan["rooms"]]
    outer = move(plan["outer"])
    walls = outer.difference(unary_union(rooms + doors + gates + windows))
    top = height - CAP_M
    parts = {"walls": _solid([(walls, 0, top)] + [(b, OPENING_HEIGHT_M, top) for b in doors + gates + windows]
                             + [(b, 0, SILL_M) for b in windows], "#e6edd9"),  # a little green: the light in the app's viewer is pink
             "wall_tops": _solid([(outer.difference(unary_union(rooms)), top, height)], "#20302b"),  # reads like the 2D plan
             "slab": _solid([(outer, -SLAB_M, 0)], "#c9c4bb"),
             "glass": _solid([(_pane(w), SILL_M, OPENING_HEIGHT_M) for w in windows], "#9fd0ee", 0.45),
             "garage_doors": _solid([(_pane(g), 0, OPENING_HEIGHT_M) for g in gates], "#aeb4b8")}
    for k, (r, g) in enumerate(zip(rooms, groups)):
        parts[f"floor_{k}_{GROUPS[g]}"] = _solid([(r, 0, FLOOR_M)], FLOOR[GROUPS[g]])
    parts |= _pieces(furniture or [], -(x0 + x1) / 2, -(y0 + y1) / 2)
    scene = trimesh.Scene()
    for name, m in parts.items():
        if m is not None:
            scene.add_geometry(m, geom_name=name, node_name=name)
    return scene


def _pane(window) -> shapely.Polygon:
    """A 4 cm thick sheet of glass in the middle of the wall opening."""
    a, b, c, d = window.bounds
    if c - a > d - b:
        return shapely.box(a, (b + d) / 2 - 0.02, c, (b + d) / 2 + 0.02)
    return shapely.box((a + c) / 2 - 0.02, b, (a + c) / 2 + 0.02, d)


def save_glb(plan: dict, groups: list[int], path: Path, furniture: list | None = None) -> Path:
    build_scene(plan, groups, furniture=furniture).export(path)
    return path
