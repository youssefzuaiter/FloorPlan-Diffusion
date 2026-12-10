"""Phase 4 tests: room topology and wall mesh extraction.

Masks come from the real rasterizer (svg_parser) applied to small SVG fixtures, so
the tests see the same wall/room/opening geometry as generated or dataset masks.

    python -m unittest tests.test_topology_mesh -v
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from src.data.svg_parser import OPENING, WALL, parse_svg, rasterize, save_mask
from src.utils.mesh_generator import build_wall_mesh, pixel_rectangles
from src.utils.topology import extract_connectivity_graph, find_rooms
from tests.test_data_pipeline import floor_xml, house, rect, space_xml, svg_xml, wall_xml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def mask_from(body: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.svg"
        path.write_text(svg_xml(floor_xml(1, body)))
        (floor,) = parse_svg(path)
    return rasterize(floor)


def by_x(rooms):
    """Room ids ordered left to right (find_rooms orders by area)."""
    return [r.id for r in sorted(rooms, key=lambda r: r.center[0])]


def outer_walls(x0, y0, x1, y1, t=15):
    return "".join(wall_xml(rect(*r)) for r in (
        (x0, y0, x1, y0 + t), (x0, y1 - t, x1, y1), (x0, y0, x0 + t, y1), (x1 - t, y0, x1, y1)))


class TestRooms(unittest.TestCase):
    def test_strip_house_rooms_and_path_graph(self):
        body, rooms = house(0, 0, 1600, 900, 4, outdoor=False)
        graph = extract_connectivity_graph(mask_from(body))
        self.assertEqual(len(graph.rooms), 4)
        order = by_x(graph.rooms)
        expected_area = {i: (r[2] - r[0]) * (r[3] - r[1]) / 1e4 for i, r in enumerate(rooms)}
        for k, room_id in enumerate(order):
            self.assertAlmostEqual(graph.rooms[room_id].area_m2, expected_area[k], delta=0.03 * expected_area[k])
        # Strips 0-1-2-3 share walls only with their neighbours, each through a door.
        for k in range(4):
            for m in range(4):
                expected = int(abs(k - m) == 1)
                self.assertEqual(graph.adjacency[order[k], order[m]], expected, (k, m))
                self.assertEqual(graph.access[order[k], order[m]], expected, (k, m))
        np.testing.assert_array_equal(graph.adjacency, graph.adjacency.T)
        self.assertEqual(np.trace(graph.adjacency), 0)

    def test_room_centers(self):
        body, rooms = house(0, 0, 1200, 800, 2, outdoor=False)
        graph = extract_connectivity_graph(mask_from(body))
        lefts = [graph.rooms[i] for i in by_x(graph.rooms)]
        # The house is centred on the canvas: x from 128 - 60 to 128 + 60 px.
        self.assertTrue(lefts[0].center[0] < 128 < lefts[1].center[0])
        for r in lefts:
            self.assertAlmostEqual(r.center[1], 127.5, delta=1.0)

    def test_open_plan_rooms_are_separate_and_open(self):
        # Kitchen and living room share an edge with no wall between them.
        body = (space_xml("Kitchen", rect(15, 15, 500, 585)) + space_xml("LivingRoom", rect(500, 15, 985, 585))
                + outer_walls(0, 0, 1000, 600))
        graph = extract_connectivity_graph(mask_from(body))
        self.assertEqual(len(graph.rooms), 2)
        self.assertEqual(graph.adjacency[0, 1], 1)
        self.assertEqual(graph.access[0, 1], 1)

    def test_corner_touch_is_not_adjacent(self):
        # 2x2 rooms split by a wall cross, no doors.
        rooms = [rect(15, 15, 495, 295), rect(505, 15, 985, 295), rect(15, 305, 495, 585), rect(505, 305, 985, 585)]
        body = ("".join(space_xml("Room", r) for r in rooms) + outer_walls(0, 0, 1000, 600)
                + wall_xml(rect(495, 15, 505, 585)) + wall_xml(rect(15, 295, 985, 305)))
        graph = extract_connectivity_graph(mask_from(body))
        self.assertEqual(len(graph.rooms), 4)
        centers = {r.id: (r.center[0] > 128, r.center[1] > 128) for r in graph.rooms}  # (right, bottom)
        ids = {v: k for k, v in centers.items()}
        tl, tr, bl, br = ids[(False, False)], ids[(True, False)], ids[(False, True)], ids[(True, True)]
        for a, b in ((tl, tr), (tl, bl), (tr, br), (bl, br)):
            self.assertEqual(graph.adjacency[a, b], 1)
        for a, b in ((tl, br), (tr, bl)):
            self.assertEqual(graph.adjacency[a, b], 0)
        self.assertEqual(graph.access.sum(), 0)  # walls only, no doors

    def test_corridor_separates_rooms(self):
        rooms = [rect(15, 15, 395, 585), rect(405, 15, 595, 585), rect(605, 15, 985, 585)]  # A | corridor | B
        body = ("".join(space_xml("Room", r) for r in rooms) + outer_walls(0, 0, 1000, 600)
                + wall_xml(rect(395, 15, 405, 585), openings=[("Door", rect(395, 100, 405, 180))])
                + wall_xml(rect(595, 15, 605, 585)))
        graph = extract_connectivity_graph(mask_from(body))
        a, corridor, b = by_x(graph.rooms)
        self.assertEqual(graph.adjacency[a, b], 0)
        self.assertEqual((graph.adjacency[a, corridor], graph.adjacency[corridor, b]), (1, 1))
        self.assertEqual((graph.access[a, corridor], graph.access[corridor, b]), (1, 0))  # only A's wall has a door

    def test_noise_specks_are_not_rooms(self):
        mask = mask_from(house(0, 0, 800, 600, 1, outdoor=False)[0])
        mask[1, 5:7, 5:7] = 1  # 4 px = 0.04 m²
        self.assertEqual(len(find_rooms(mask)), 1)

    def test_topology_cli(self):
        with tempfile.TemporaryDirectory() as d:
            png = Path(d) / "plan.png"
            save_mask(mask_from(house(0, 0, 1200, 800, 3, outdoor=False)[0]), png)
            result = subprocess.run([sys.executable, "-m", "src.utils.topology", str(png), "--preview", str(Path(d) / "g.png")],
                                    cwd=PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("3 rooms", result.stdout)
            self.assertTrue((Path(d) / "g.png").exists())


class TestMesh(unittest.TestCase):
    def test_rectangles_cover_pixels_exactly_once(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            pixels = rng.random((40, 30)) < 0.4
            cover = np.zeros((40, 30), int)
            for r0, c0, r1, c1 in pixel_rectangles(pixels):
                self.assertTrue(r0 < r1 and c0 < c1)
                cover[r0:r1, c0:c1] += 1
            np.testing.assert_array_equal(cover, pixels.astype(int))

    def wall_with_door(self):
        mask = np.zeros((3, 256, 256), np.uint8)
        mask[WALL, 100:102, 50:100] = 1      # a 5 m x 0.2 m wall
        mask[OPENING, 100:102, 71:79] = 1    # with a 0.8 m door in it
        return mask

    def test_door_gap_lintel_and_volume(self):
        mesh = build_wall_mesh(self.wall_with_door())
        self.assertTrue(mesh.is_watertight)
        np.testing.assert_allclose(mesh.bounds[1] - mesh.bounds[0], (5.0, 0.2, 2.8), atol=1e-9)
        walls_m2, door_m2 = 2 * 42 * 0.01, 2 * 8 * 0.01
        self.assertAlmostEqual(mesh.volume, walls_m2 * 2.8 + door_m2 * 0.7, places=9)
        # The model is centred on the wall, and the doorway is too: x in [-0.4, 0.4] m.
        v = mesh.vertices
        in_doorway = np.abs(v[:, 0]) < 0.4 - 1e-9
        self.assertFalse((in_doorway & (v[:, 2] < 2.1 - 1e-9)).any())  # nothing below the lintel
        lintel = v[np.isclose(v[:, 2], 2.1)]
        self.assertTrue(len(lintel) and (np.abs(lintel[:, 0]) <= 0.4 + 1e-9).all())

    def test_full_height_gap(self):
        mesh = build_wall_mesh(self.wall_with_door(), opening_height_m=2.8)
        self.assertAlmostEqual(mesh.volume, 2 * 42 * 0.01 * 2.8, places=9)
        self.assertEqual(len(mesh.faces) // 12, 2)  # two wall pieces, no lintel

    def test_custom_height_and_floor(self):
        mesh = build_wall_mesh(self.wall_with_door(), height_m=3.0, floor=True)
        self.assertAlmostEqual(mesh.bounds[0][2], -0.1)
        self.assertAlmostEqual(mesh.bounds[1][2], 3.0)

    def test_real_plan_mesh_matches_mask_and_round_trips_through_obj(self):
        mask = mask_from(house(0, 0, 1400, 900, 3)[0])
        mesh = build_wall_mesh(mask)
        self.assertTrue(mesh.is_watertight)
        solid = (mask[WALL].astype(bool) & ~mask[OPENING].astype(bool)).sum()
        lintel = (mask[WALL].astype(bool) & mask[OPENING].astype(bool)).sum()
        self.assertAlmostEqual(mesh.volume, (solid * 2.8 + lintel * 0.7) * 0.01, places=6)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plan.obj"
            mesh.export(path)
            loaded = trimesh.load(path, force="mesh")
        np.testing.assert_allclose(loaded.bounds, mesh.bounds, atol=1e-6)

    def test_mesh_cli(self):
        with tempfile.TemporaryDirectory() as d:
            png = Path(d) / "plan.png"
            save_mask(mask_from(house(0, 0, 1200, 800, 2)[0]), png)
            result = subprocess.run([sys.executable, "-m", "src.utils.mesh_generator", str(png), "--floor"],
                                    cwd=PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("watertight: True", result.stdout)
            self.assertTrue(png.with_suffix(".obj").exists())


if __name__ == "__main__":
    unittest.main()
