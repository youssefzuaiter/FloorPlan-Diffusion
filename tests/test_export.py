"""CAD drawing and Blender file of a finished plan."""

import subprocess
from collections import Counter
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from ezdxf import bbox
from shapely.geometry import Polygon

from src.v2.build import build_plan
from src.v2.data import GROUPS
from src.v2.export import blender_program, cad_program, plan_shapes, save_blend, save_dxf

G = [GROUPS.index(n) for n in ("living", "bedroom", "bath", "entry")]
SHAPES = [[[0, 0], [5, 0], [5, 4], [0, 4]], [[5, 0], [9, 0], [9, 4], [5, 4]], [[0, 4], [3, 4], [3, 6], [0, 6]], [[3, 4], [9, 4], [9, 6], [3, 6]]]


@pytest.fixture(scope="module")
def plan():
    return build_plan(SHAPES, G, 54.0)


def test_dxf_has_every_room_door_and_window_at_real_size(plan, tmp_path):
    doc = ezdxf.readfile(save_dxf(plan, G, tmp_path / "plan.dxf"))
    assert not doc.audit().errors and doc.units == ezdxf.units.MM
    msp = doc.modelspace()
    rooms = [Polygon(e.get_points("xy")) for e in msp.query('LWPOLYLINE[layer=="ROOMS"]')]
    assert sum(r.area for r in rooms) / 1e6 == pytest.approx(plan["area_m2"], abs=0.01) and len(rooms) == 4
    blocks = Counter(e.dxf.name for e in msp.query("INSERT"))
    assert blocks == {"DOOR": len(plan["doors"]), "FRONT DOOR": len(plan["entrances"]), "WINDOW": len(plan["windows"])}
    assert all(Polygon(e.get_points("xy")).is_valid for e in msp.query('LWPOLYLINE[layer=="WALLS"]'))  # no line left across a door
    x0, y0, x1, y1 = plan["outer"].bounds
    wall = bbox.extents(msp.query('LWPOLYLINE[layer=="WALLS"]'))
    assert np.allclose([wall.size.x, wall.size.y], [1000 * (x1 - x0), 1000 * (y1 - y0)], atol=0.5)
    assert sorted(round(d.get_measurement()) for d in msp.query("DIMENSION")) == sorted(round(1000 * v) for v in (x1 - x0, y1 - y0))
    assert any("Bedroom" in e.text and "m²" in e.text for e in msp.query("MTEXT"))


def test_doors_and_windows_in_the_dxf_are_where_the_plan_has_them(plan, tmp_path):
    msp, shapes = ezdxf.readfile(save_dxf(plan, G, tmp_path / "plan.dxf")).modelspace(), plan_shapes(plan, G)
    for insert, d in zip(msp.query('INSERT[layer=="DOORS"]'), shapes["doors"], strict=True):
        leaf = next(e for e in insert.virtual_entities() if e.dxftype() == "LINE")
        assert np.allclose([leaf.dxf.start.vec2, leaf.dxf.end.vec2], 1000 * np.array([d["hinge"], d["open"]]), atol=0.2)
    for insert, w in zip(msp.query('INSERT[layer=="WINDOWS"]'), shapes["windows"], strict=True):
        frame = next(e for e in insert.virtual_entities() if e.dxftype() == "LWPOLYLINE")
        assert Polygon(frame.get_points("xy")).symmetric_difference(Polygon(1000 * np.array(w["box"][0][0]))).area < 1000


def test_the_plan_is_not_mirrored(plan):
    top = min(range(4), key=lambda i: plan["rooms"][i].centroid.y)  # y points down in a plan
    shapes = plan_shapes(plan, G)["rooms"]
    assert max(range(4), key=lambda i: Polygon(shapes[i]["shape"][0][0]).centroid.y) == top


def test_autocad_is_found_in_its_own_folder_and_preferred(tmp_path):
    assert cad_program([str(tmp_path)]) is None
    (tmp_path / "LibreCAD.app").mkdir()
    assert cad_program([str(tmp_path)]).endswith("LibreCAD.app")
    for app in ("AutoCAD 2026", "AutoCAD Plot Style Editor 2026", "Remove AutoCAD 2026"):
        (tmp_path / "Autodesk" / "AutoCAD 2026" / f"{app}.app").mkdir(parents=True)
    assert cad_program([str(tmp_path)]).endswith("/AutoCAD 2026.app")
    (tmp_path / "Autodesk" / "AutoCAD 2027" / "AutoCAD 2027.app").mkdir(parents=True)
    assert cad_program([str(tmp_path)]).endswith("/AutoCAD 2027.app")


@pytest.mark.skipif(blender_program() is None, reason="Blender is not installed")
def test_blender_file_opens_with_named_objects_of_the_right_size(plan, tmp_path):
    path = save_blend(plan, G, tmp_path / "plan.blend")
    look = "import bpy; o = bpy.data.objects; print('SEEN', len(bpy.data.collections['Doors'].objects), len(bpy.data.collections['Windows'].objects), 'Bedroom' in o, *[round(v, 2) for v in o['Walls'].dimensions])"
    out = subprocess.run([blender_program(), "-b", str(path), "--python-expr", look], capture_output=True, text=True, timeout=60).stdout
    x0, y0, x1, y1 = plan["outer"].bounds
    seen = next(line for line in out.splitlines() if line.startswith("SEEN")).split()[1:]
    assert seen[:3] == [str(len(plan["doors"] + plan["entrances"])), str(len(plan["windows"])), "True"]
    assert np.allclose([float(v) for v in seen[3:]], [x1 - x0, y1 - y0, 2.8], atol=0.011)
