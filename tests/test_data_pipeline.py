"""Phase 1 data pipeline tests.

Fixtures are small SVGs written in the CubiCasa5K structure seen in the real files:
`Floorplan Floor-N` groups, `Space <Type>` groups that also contain dimension-mark
polygons (which must be ignored), doors and windows nested inside their wall's group,
and point lists with a repeated closing point and a trailing space.

    python -m unittest -v
"""

import contextlib
import http.server
import io
import json
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import download_cubicasa
from src.data.constraints import NULL_INDEX, AreaBounds, denormalize_area, normalize_area
from src.data.dataset import CubiCasaDataset, train_transforms
from src.data.download_cubicasa import download, extract, md5, verify
from src.data.svg_parser import (
    OPENING,
    ROOM,
    WALL,
    load_mask,
    parse_points,
    parse_svg,
    polygon_area,
    rasterize,
    save_mask,
)
from src.models.constraint_embeddings import CategoricalEmbedding
from src.utils.topology import find_rooms

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --- SVG fixtures ---------------------------------------------------------------

def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def polygon_xml(points):
    pts = list(points) + [points[0]]  # real files repeat the first point and end with a space
    return '<polygon points="' + "".join(f"{x:.2f},{y:.2f} " for x, y in pts) + '"/>'


def space_xml(room_type, points):
    return (
        f'<g id="{uuid.uuid4()}" class="Space {room_type}">{polygon_xml(points)}'
        '<g transform="matrix(1,0,0,1,0,0)" class="Dimension"><g style="display: none;" class="Visual">'
        '<g id="mark1" class="DimensionMark" transform="matrix(1,0,0,1,150,0)"><polygon points="-5,5,0,0,5,5"/></g>'
        '<g id="mark2" class="DimensionMark" transform="matrix(1,0,0,1,300,90)"><polygon points="-5,-5,0,0,-5,5"/></g>'
        "</g></g></g>"
    )


def wall_xml(points, openings=(), wall_id="Wall"):
    inner = "".join(
        f'<g id="{kind}" class="{kind} Regular">{polygon_xml(p)}'
        '<g class="Panel Left"><polygon points="0,0 30,0 30,5 0,5 "/></g></g>'
        for kind, p in openings
    )
    return f'<g id="{wall_id}" class="{wall_id} External">{polygon_xml(points)}{inner}</g>'


def floor_xml(n, body):
    return f'<g class="Floor"><g id="Floor-{n}" class="Floorplan Floor-{n}">{body}</g></g>'


def svg_xml(*floors):
    return (
        '<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="3000" height="2000">'
        '<defs/><g id="Model" class="Model v1-1">' + "".join(floors) + "</g></svg>"
    )


def house(x0, y0, width, height, n_rooms, outdoor=True):
    """A rectangular house: 15 cm outer walls, n_rooms strips split by 10 cm walls,
    one door per interior wall, one window, and optionally a balcony with a railing.

    Returns (floor body XML, list of indoor room rectangles as (x0, y0, x1, y1)).
    """
    x1, y1, t = x0 + width, y0 + height, 15
    walls = [
        wall_xml(rect(x0, y0, x1, y0 + t), openings=[("Window", rect(x0 + 50, y0, x0 + 150, y0 + t))]),
        wall_xml(rect(x0, y1 - t, x1, y1)),
        wall_xml(rect(x0, y0, x0 + t, y1)),
        wall_xml(rect(x1 - t, y0, x1, y1)),
    ]
    edges = np.linspace(x0 + t, x1 - t, n_rooms + 1)
    rooms = []
    for i in range(n_rooms):
        left = edges[i] + (5 if i > 0 else 0)
        right = edges[i + 1] - (5 if i < n_rooms - 1 else 0)
        rooms.append((left, y0 + t, right, y1 - t))
        if i > 0:
            e = edges[i]
            walls.append(wall_xml(rect(e - 5, y0 + t, e + 5, y1 - t), openings=[("Door", rect(e - 5, y0 + 40, e + 5, y0 + 120))]))
    body = "".join(space_xml("Bedroom" if i else "LivingRoom", rect(*r)) for i, r in enumerate(rooms))
    if outdoor:
        body += space_xml("Outdoor", rect(x0, y1, x0 + 200, y1 + 120))
        body += wall_xml(rect(x0, y1 + 115, x0 + 200, y1 + 120), wall_id="Railing")
    return body + "".join(walls), rooms


def rect_area_m2(r):
    return (r[2] - r[0]) * (r[3] - r[1]) / 1e4


def write_fixture_dataset(root: Path, n_train=24, n_val=4, n_test=4, seed=0):
    """A CubiCasa5K-shaped folder (split files + plan folders) with known geometry.

    Besides ordinary one-floor plans it contains, in the train split: a two-floor
    plan, a plan whose only floor is too large for the canvas, a plan with an
    outdoor-only floor, and an unparsable SVG.
    Returns {split: [(plan, floor_name, area_m2, room_count), ...]} for kept floors.
    """
    rng = random.Random(seed)
    expected = {"train": [], "val": [], "test": []}
    lines = {"train": [], "val": [], "test": []}

    def add(split, name, svg_text):
        folder = root / "high_quality" / name
        folder.mkdir(parents=True)
        (folder / "model.svg").write_text(svg_text)
        (folder / "F1_scaled.png").write_bytes(b"")  # verify() only checks that it exists
        lines[split].append(f"/high_quality/{name}/")

    plan_id = 100
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for _ in range(n):
            w, h, k = rng.randint(600, 1800), rng.randint(500, 1400), rng.randint(1, 6)
            body, rooms = house(rng.randint(0, 300), rng.randint(0, 300), w, h, k)
            add(split, str(plan_id), svg_xml(floor_xml(1, body)))
            expected[split].append((f"high_quality/{plan_id}", "Floor-1", sum(map(rect_area_m2, rooms)), k))
            plan_id += 1

    body1, rooms1 = house(0, 0, 900, 700, 3)
    body2, rooms2 = house(1100, 0, 700, 600, 2)
    add("train", "two_floors", svg_xml(floor_xml(1, body1), floor_xml(2, body2)))
    expected["train"] += [("high_quality/two_floors", "Floor-1", sum(map(rect_area_m2, rooms1)), 3),
                          ("high_quality/two_floors", "Floor-2", sum(map(rect_area_m2, rooms2)), 2)]
    add("train", "too_big", svg_xml(floor_xml(1, house(0, 0, 3000, 1000, 4)[0])))
    add("train", "outdoor_only", svg_xml(floor_xml(1, space_xml("Outdoor", rect(0, 0, 300, 200)))))
    add("train", "broken", '<?xml version="1.0"?><svg><g class="Floorplan Floor-1"><g id="Wall"><polygon points="1,2"/></g></g></svg>')

    for split, entries in lines.items():
        (root / f"{split}.txt").write_text("\n".join(entries) + "\n")
    return expected


# --- svg_parser -----------------------------------------------------------------

class TestSvgParser(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text, name="model.svg"):
        path = self.dir / name
        path.write_text(text)
        return path

    def test_parse_points_formats(self):
        np.testing.assert_array_equal(parse_points("1,2 3,4 5,6 "), [[1, 2], [3, 4], [5, 6]])
        np.testing.assert_array_equal(parse_points("1,2,3,4,5,6"), [[1, 2], [3, 4], [5, 6]])
        for bad in ("1,2", "1,2 3,4 5"):
            with self.assertRaises(ValueError):
                parse_points(bad)

    def test_polygon_area(self):
        self.assertEqual(polygon_area(np.array(rect(0, 0, 400, 300), float)), 120_000)
        self.assertEqual(polygon_area(np.array([(0, 0), (4, 0), (0, 3)], float)), 6)
        # The repeated closing point in real files adds nothing.
        self.assertEqual(polygon_area(np.array(rect(0, 0, 4, 3) + [(0, 0), (0, 0)], float)), 12)

    def test_parse_floor_contents(self):
        body, rooms = house(100, 100, 1000, 800, 3)
        (floor,) = parse_svg(self.write(svg_xml(floor_xml(1, body))))
        self.assertEqual(floor.name, "Floor-1")
        self.assertEqual(floor.room_count, 3)  # the balcony (Outdoor) is not a room
        self.assertEqual([r.type for r in floor.rooms], ["LivingRoom", "Bedroom", "Bedroom"])
        self.assertAlmostEqual(floor.area_m2, sum(map(rect_area_m2, rooms)), places=6)
        self.assertEqual(len(floor.walls), 6)  # 4 outer + 2 interior; the railing is not a wall
        self.assertEqual(len(floor.openings), 3)  # 1 window + 2 doors, found inside their walls
        # Only each group's own outline is read, not the dimension marks or door panels.
        self.assertTrue(all(len(r.polygon) == 5 for r in floor.rooms))
        self.assertTrue(all(len(p) == 5 for p in floor.openings))

    def test_multi_floor_parsed_separately(self):
        body1, _ = house(0, 0, 900, 700, 3)
        body2, _ = house(1100, 0, 700, 600, 2)
        floors = parse_svg(self.write(svg_xml(floor_xml(1, body1), floor_xml(2, body2))))
        self.assertEqual([f.name for f in floors], ["Floor-1", "Floor-2"])
        self.assertEqual([f.room_count for f in floors], [3, 2])
        self.assertLess(floors[0].bounds()[1][0], floors[1].bounds()[0][0])

    def test_rasterize_channels_area_and_centering(self):
        body, rooms = house(500, 300, 1000, 800, 1, outdoor=False)
        (floor,) = parse_svg(self.write(svg_xml(floor_xml(1, body))))
        mask = rasterize(floor, size=256, cm_per_px=10)
        self.assertEqual(mask.shape, (3, 256, 256))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask)) <= {0, 1})
        # 970 x 770 cm room at 10 cm/px is 97 x 77 px. Its outline is cleared, so the
        # region keeps the pixels strictly inside it.
        self.assertTrue(95 * 75 <= mask[ROOM].sum() <= 97 * 77)
        # The 1000 x 800 cm footprint is centred: 100 x 80 px around pixel 127.5.
        ys, xs = np.nonzero(mask.max(axis=0))
        self.assertAlmostEqual((xs.min() + xs.max()) / 2, 127.5, delta=1)
        self.assertAlmostEqual((ys.min() + ys.max()) / 2, 127.5, delta=1)
        self.assertTrue(99 <= xs.max() - xs.min() + 1 <= 101)
        self.assertTrue(79 <= ys.max() - ys.min() + 1 <= 81)
        self.assertGreater(mask[WALL].sum(), 0)
        self.assertGreater(mask[OPENING].sum(), 0)
        # The window sits in the top wall, so its pixels are wall pixels too.
        self.assertTrue((mask[WALL][mask[OPENING] == 1] == 1).all())

    def test_fixed_scale_keeps_area_measurable(self):
        # At a fixed scale the mask's room area (measured as topology.find_rooms does)
        # matches the annotated area for small and large plans alike.
        for i, size in enumerate(((600, 500), (1200, 1000), (2200, 1400))):
            body = house(0, 0, *size, 3, outdoor=False)[0]
            (floor,) = parse_svg(self.write(svg_xml(floor_xml(1, body)), f"{i}.svg"))
            measured = sum(r.area_m2 for r in find_rooms(rasterize(floor)))
            self.assertAlmostEqual(measured / floor.area_m2, 1.0, delta=0.03)

    def test_open_plan_rooms_stay_separate(self):
        # Two spaces sharing an edge with no wall: the cleared outlines keep them apart.
        body = space_xml("Kitchen", rect(0, 0, 400, 300)) + space_xml("LivingRoom", rect(400, 0, 900, 300))
        (floor,) = parse_svg(self.write(svg_xml(floor_xml(1, body))))
        mask = rasterize(floor)
        self.assertEqual(mask[WALL].sum(), 0)
        self.assertEqual(len(find_rooms(mask)), 2)

    def test_sliver_spaces_are_dropped(self):
        body = space_xml("Room", rect(0, 0, 400, 300)) + space_xml("Closet", rect(400, 0, 430, 30))  # 0.09 m²
        (floor,) = parse_svg(self.write(svg_xml(floor_xml(1, body))))
        self.assertEqual([r.type for r in floor.rooms], ["Room"])

    def test_fits(self):
        (big,) = parse_svg(self.write(svg_xml(floor_xml(1, house(0, 0, 3000, 1000, 2, outdoor=False)[0])), "big.svg"))
        (ok,) = parse_svg(self.write(svg_xml(floor_xml(1, house(0, 0, 2500, 1000, 2, outdoor=False)[0])), "ok.svg"))
        self.assertFalse(big.fits(256, 10))
        self.assertTrue(ok.fits(256, 10))
        self.assertTrue(big.fits(256, 12))

    def test_overlapping_walls_fill_completely(self):
        # Walls overlap at every junction. Drawn in a single fillPoly call, the overlap
        # would be left empty (even-odd rule).
        body = space_xml("Room", rect(0, 0, 100, 100)) + wall_xml(rect(0, 0, 400, 40)) + wall_xml(rect(0, 0, 40, 400))
        (floor,) = parse_svg(self.write(svg_xml(floor_xml(1, body))))
        mask = rasterize(floor, cm_per_px=10)
        ys, xs = np.nonzero(mask[WALL])
        corner = mask[WALL, ys.min():ys.min() + 4, xs.min():xs.min() + 4]
        self.assertTrue(corner.all())

    def test_save_load_roundtrip_keeps_channel_order(self):
        mask = np.zeros((3, 32, 32), np.uint8)
        mask[0, :4], mask[1, :, :4], mask[2, 10:12, 10:12] = 1, 1, 1
        save_mask(mask, self.dir / "m.png")
        np.testing.assert_array_equal(load_mask(self.dir / "m.png"), mask)

    def test_cli_preview(self):
        body1, _ = house(0, 0, 900, 700, 3)
        body2, _ = house(1100, 0, 700, 600, 2)
        svg = self.write(svg_xml(floor_xml(1, body1), floor_xml(2, body2)))
        result = subprocess.run(
            [sys.executable, "-m", "src.data.svg_parser", str(svg), "--preview", str(self.dir / "p.png")],
            cwd=PROJECT_ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Floor-2: 2 rooms", result.stdout)
        self.assertTrue((self.dir / "p_Floor-1.png").exists() and (self.dir / "p_Floor-2.png").exists())


# --- augmentation ---------------------------------------------------------------

class TestTransforms(unittest.TestCase):
    def test_flips_and_rotations_cover_the_dihedral_group_uniformly(self):
        x = torch.arange(3 * 6 * 6, dtype=torch.float32).reshape(3, 6, 6)  # no symmetry of its own
        group = [torch.rot90(t, k, dims=(-2, -1)) for t in (x, x.flip(-1)) for k in range(4)]
        transform = train_transforms()
        torch.manual_seed(0)
        hits = [0] * 8
        for _ in range(1600):
            y = transform(x)
            matches = [i for i, g in enumerate(group) if torch.equal(y, g)]
            self.assertEqual(len(matches), 1, "output is not a symmetry of the input")
            hits[matches[0]] += 1
        self.assertTrue(all(150 <= h <= 250 for h in hits), hits)  # 200 expected each


# --- constraints ----------------------------------------------------------------

class TestConstraints(unittest.TestCase):
    def test_normalize_area_endpoints_clamp_and_roundtrip(self):
        b = AreaBounds(20.0, 300.0)
        self.assertEqual(normalize_area(20.0, b), 0.0)
        self.assertEqual(normalize_area(300.0, b), 1.0)
        self.assertEqual(normalize_area(5.0, b), 0.0)
        self.assertEqual(normalize_area(1e4, b), 1.0)
        for log in (True, False):
            for area in (20.0, 45.0, 120.0, 300.0):
                x = normalize_area(area, b, log=log)
                self.assertTrue(0.0 <= x <= 1.0)
                self.assertAlmostEqual(denormalize_area(x, b, log=log), area, places=6)

    def test_bounds_validation(self):
        with self.assertRaises(ValueError):
            AreaBounds(100.0, 100.0)
        with self.assertRaises(ValueError):
            normalize_area(0.0, AreaBounds(1.0, 2.0))

    def test_categorical_embedding_reserves_null_row(self):
        emb = CategoricalEmbedding(num_categories=30, dim=64)
        self.assertEqual(emb.table.num_embeddings, 31)
        self.assertEqual(emb(torch.tensor([NULL_INDEX, 1, 30])).shape, (3, 64))


# --- dataset --------------------------------------------------------------------

class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.raw, cls.processed = root / "cubicasa5k", root / "processed"
        cls.expected = write_fixture_dataset(cls.raw)
        cls.train = CubiCasaDataset("train", cls.processed, cls.raw)  # builds the cache

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_index_rows_and_skips(self):
        for split in ("train", "val", "test"):
            ds = CubiCasaDataset(split, self.processed, self.raw)
            got = sorted(zip(ds.rows["plan"], ds.rows["floor"]))
            self.assertEqual(got, sorted((p, f) for p, f, _, _ in self.expected[split]))
        skipped = pd.read_csv(self.processed / "skipped.csv", keep_default_na=False)
        reasons = {(row.plan, row.floor): row.reason.split(":")[0] for row in skipped.itertuples()}
        self.assertEqual(reasons, {
            ("high_quality/too_big", "Floor-1"): "larger than canvas",
            ("high_quality/outdoor_only", "Floor-1"): "no indoor rooms",
            ("high_quality/broken", ""): "parse error",
        })

    def test_labels_match_geometry(self):
        rows = self.train.rows.set_index(["plan", "floor"])
        for plan, floor, area, count in self.expected["train"]:
            self.assertAlmostEqual(rows.loc[(plan, floor), "area_m2"], area, places=3)
            self.assertEqual(rows.loc[(plan, floor), "room_count"], count)

    def test_item_fields(self):
        item = CubiCasaDataset("val", self.processed, self.raw)[0]
        self.assertEqual(set(item), {"mask", "constraints", "area", "area_m2", "room_count"})
        self.assertEqual(item["mask"].shape, (3, 256, 256))
        self.assertEqual(item["mask"].dtype, torch.float32)
        self.assertEqual(item["constraints"].shape, (2,))
        self.assertEqual(item["constraints"][0].item(), item["area"].item())
        self.assertEqual(item["constraints"][1].item(), item["room_count"].item())
        self.assertEqual(item["room_count"].dtype, torch.int64)
        self.assertTrue(0.0 <= item["area"].item() <= 1.0)

    def test_eval_splits_are_not_augmented(self):
        val = CubiCasaDataset("val", self.processed, self.raw)
        self.assertIsNone(val.transform)
        stored = load_mask(self.processed / val.rows.loc[0, "mask"])
        np.testing.assert_array_equal(val[0]["mask"].numpy(), stored)

    def test_train_augmentation_preserves_pixels_per_channel(self):
        self.assertIsNotNone(self.train.transform)
        stored = load_mask(self.processed / self.train.rows.loc[0, "mask"])
        torch.manual_seed(1)
        for _ in range(8):
            mask = self.train[0]["mask"]
            np.testing.assert_array_equal(mask.sum(dim=(1, 2)).numpy(), stored.sum(axis=(1, 2)))

    def test_all_splits_share_train_bounds(self):
        bounds = self.train.area_bounds
        train_areas = self.train.rows["area_m2"]
        self.assertEqual((bounds.low, bounds.high), (train_areas.min(), train_areas.max()))
        for split in ("val", "test"):
            self.assertEqual(CubiCasaDataset(split, self.processed, self.raw).area_bounds, bounds)

    def test_stale_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "processed"
            shutil.copytree(self.processed, copy)
            (copy / "meta.json").write_text(json.dumps({"cm_per_px": 7.0, "image_size": 256}))
            with self.assertRaises(RuntimeError):
                CubiCasaDataset("train", copy, self.raw)

    def test_dataloader_batch_of_16(self):
        batch = next(iter(DataLoader(self.train, batch_size=16, shuffle=True)))
        self.assertEqual(batch["mask"].shape, (16, 3, 256, 256))
        self.assertEqual(batch["constraints"].shape, (16, 2))
        self.assertEqual(batch["room_count"].shape, (16,))
        self.assertTrue(((batch["area"] >= 0) & (batch["area"] <= 1)).all())

    def test_verify_dataloader_script(self):
        result = subprocess.run(
            [sys.executable, "-m", "src.data.verify_dataloader",
             "--processed-dir", str(self.processed), "--dataset-dir", str(self.raw)],
            cwd=PROJECT_ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("(16, 3, 256, 256)", result.stdout)
        self.assertIn("OK:", result.stdout)


# --- download -------------------------------------------------------------------

class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves payload with Range support. The first response for each chunk sends half
    the bytes and closes the connection without an error, like Zenodo sometimes does."""

    payload = b""
    seen_ends: set = set()  # a chunk keeps its end byte when it resumes
    honour_range = True

    def do_GET(self):
        header = self.headers.get("Range")
        if header is None or not self.honour_range:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(self.payload)
            return
        start, end = (int(v) for v in header.removeprefix("bytes=").split("-"))
        body = self.payload[start:end + 1]
        first_time = end not in self.seen_ends
        self.seen_ends.add(end)
        self.send_response(206)
        self.send_header("Connection", "close")  # no Content-Length: the body ends when the socket closes
        self.end_headers()
        self.wfile.write(body[: len(body) // 2] if first_time else body)
        self.close_connection = True

    def log_message(self, *args):
        pass


class TestDownload(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())  # progress and verify() output
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def serve(self, payload, honour_range=True):
        handler = type("Handler", (_RangeHandler,), {"payload": payload, "seen_ends": set(), "honour_range": honour_range})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/cubicasa5k.zip"

    def test_download_resumes_short_responses_and_joins_chunks(self):
        payload = np.random.default_rng(0).integers(0, 256, 10_500, dtype=np.uint8).tobytes()
        url = self.serve(payload)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(download_cubicasa, "CHUNK_BYTES", 1000):
            dest = Path(d) / "a.zip"
            download(url, dest, len(payload), connections=4)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["a.zip"])  # chunk files removed

    def test_download_keeps_existing_chunks(self):
        payload = bytes(range(256)) * 20
        url = self.serve(payload)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(download_cubicasa, "CHUNK_BYTES", 1000):
            dest = Path(d) / "a.zip"
            (Path(d) / "a.zip.part-001").write_bytes(payload[1000:1600])  # left by an interrupted run
            download(url, dest, len(payload), connections=2)
            self.assertEqual(dest.read_bytes(), payload)

    def test_download_refuses_server_without_range_support(self):
        url = self.serve(b"x" * 3000, honour_range=False)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(download_cubicasa, "CHUNK_BYTES", 1000):
            with self.assertRaises(RuntimeError):
                download(url, Path(d) / "a.zip", 3000, connections=2)

    def test_md5(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "f").write_bytes(b"abc")
            self.assertEqual(md5(Path(d) / "f"), "900150983cd24fb0d6963f7d28e17f72")

    def test_extract_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "evil.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../escaped.svg", b"x")
            with self.assertRaises(ValueError):
                extract(archive, Path(d) / "out")
            self.assertFalse((Path(d) / "escaped.svg").exists())

    def test_extract_and_verify(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src" / "cubicasa5k"
            write_fixture_dataset(src, n_train=3, n_val=1, n_test=1)
            archive = Path(d) / "cubicasa5k.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                for p in src.rglob("*"):
                    zf.write(p, p.relative_to(src.parent).as_posix())
            extract(archive, Path(d) / "out")
            dataset_dir = Path(d) / "out" / "cubicasa5k"
            self.assertTrue(verify(dataset_dir, expected_plans=9))  # 5 ordinary + 4 special train plans
            (dataset_dir / "high_quality" / "100" / "model.svg").unlink()
            self.assertFalse(verify(dataset_dir, expected_plans=9))


if __name__ == "__main__":
    unittest.main()
