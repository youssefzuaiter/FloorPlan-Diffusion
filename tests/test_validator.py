"""Phase 5 tests: DesignValidator rule checks.

    python -m unittest tests.test_validator -v
"""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.svg_parser import save_mask
from src.utils.validator import DesignValidator
from tests.test_data_pipeline import rect, space_xml, wall_xml
from tests.test_topology_mesh import mask_from, outer_walls

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def area_in(violation: str) -> float:
    return float(re.search(r"\(([\d.]+) m²", violation).group(1))


def two_rooms(door=True):
    """A 10 x 6 m house split into two 5 x 6 m rooms, optionally with a door between them."""
    openings = [("Door", rect(495, 200, 505, 290))] if door else []
    return (space_xml("Bedroom", rect(15, 15, 495, 585)) + space_xml("LivingRoom", rect(505, 15, 985, 585))
            + outer_walls(0, 0, 1000, 600) + wall_xml(rect(495, 15, 505, 585), openings=openings))


class TestDesignValidator(unittest.TestCase):
    def test_valid_plan(self):
        v = DesignValidator(mask_from(two_rooms()))
        self.assertEqual(len(v.rooms), 2)
        self.assertEqual(v.check_topology(), [])
        self.assertEqual(v.check_code_compliance(), [])
        self.assertEqual(v.check_structural_feasibility(), [])
        self.assertEqual(v.validate_all(), "VALID")

    def test_detached_room_is_unreachable(self):
        body = two_rooms() + space_xml("Storage", rect(1215, 15, 1585, 385)) + outer_walls(1200, 0, 1600, 400)
        v = DesignValidator(mask_from(body))
        violations = v.check_topology()
        self.assertEqual(len(violations), 1)
        self.assertAlmostEqual(area_in(violations[0]), 3.7 * 3.7, delta=0.3)  # the shed
        self.assertIn("not reachable", violations[0])

    def test_door_access_mode(self):
        v = DesignValidator(mask_from(two_rooms(door=False)))
        self.assertEqual(v.check_topology(), [])  # they share a wall
        strict = DesignValidator(v.mask, require_door_access=True)
        self.assertEqual(len(strict.check_topology()), 1)  # but there is no way through it
        self.assertEqual(DesignValidator(mask_from(two_rooms(door=True)), require_door_access=True).check_topology(), [])

    def test_small_service_rooms_are_allowed(self):
        # A 1.8 x 1.2 m closet next to two 4.8 x 5.7 m rooms: the plan has habitable rooms, so it passes.
        body = two_rooms() + space_xml("Closet", rect(1005, 15, 1185, 135)) + outer_walls(985, 0, 1200, 150)
        self.assertEqual(DesignValidator(mask_from(body)).check_code_compliance(), [])

    def test_plan_without_a_habitable_room_is_flagged(self):
        # Four 2.8 x 2.8 m cells (7.8 m² each): nothing reaches 8 m².
        rooms = [rect(15, 15, 295, 295), rect(305, 15, 585, 295), rect(15, 305, 295, 585), rect(305, 305, 585, 585)]
        body = ("".join(space_xml("Room", r) for r in rooms) + outer_walls(0, 0, 600, 600)
                + wall_xml(rect(295, 15, 305, 585), openings=[("Door", rect(295, 100, 305, 180))])
                + wall_xml(rect(15, 295, 585, 305), openings=[("Door", rect(100, 295, 180, 305))]))
        v = DesignValidator(mask_from(body))
        (violation,) = v.check_code_compliance()
        self.assertIn("0 of 4 rooms reach the 8 m² habitable minimum", violation)
        self.assertEqual(DesignValidator(v.mask, min_room_area_m2=7.0).check_code_compliance(), [])

    def test_min_habitable_rooms(self):
        mask = mask_from(two_rooms())  # two rooms of ~27 m²
        self.assertEqual(DesignValidator(mask, min_habitable_rooms=2).check_code_compliance(), [])
        (violation,) = DesignValidator(mask, min_habitable_rooms=3).check_code_compliance()
        self.assertIn("2 of 2 rooms", violation)

    def test_span_over_limit_between_walls(self):
        v = DesignValidator(mask_from(space_xml("LivingRoom", rect(15, 15, 1185, 1185)) + outer_walls(0, 0, 1200, 1200)))
        violations = v.check_structural_feasibility()
        self.assertEqual(len(violations), 1)
        span = float(re.search(r"\(([\d.]+) m between walls", violations[0]).group(1))
        self.assertAlmostEqual(span, 11.7, delta=0.2)  # 12 m minus two 15 cm walls, to the pixel
        self.assertGreater(v.unsupported.sum(), 0)

    def test_long_narrow_room_spans_its_short_side(self):
        v = DesignValidator(mask_from(space_xml("Hall", rect(15, 15, 2085, 585)) + outer_walls(0, 0, 2100, 600)))
        self.assertEqual(v.check_structural_feasibility(), [])  # 20.7 m long but only 5.7 m wide

    def test_wall_with_door_still_supports(self):
        # The 12 x 12 m room from above, split by a wall that has a door in it.
        body = (space_xml("Room", rect(15, 15, 595, 1185)) + space_xml("Room", rect(605, 15, 1185, 1185))
                + outer_walls(0, 0, 1200, 1200)
                + wall_xml(rect(595, 15, 605, 1185), openings=[("Door", rect(595, 500, 605, 590))]))
        self.assertEqual(DesignValidator(mask_from(body)).check_structural_feasibility(), [])

    def test_room_without_opposite_walls_is_unsupported(self):
        # Walls only on the top and left: no span between parallel walls in either direction.
        body = space_xml("Room", rect(15, 15, 785, 585)) + wall_xml(rect(0, 0, 800, 15)) + wall_xml(rect(0, 0, 15, 600))
        violations = DesignValidator(mask_from(body)).check_structural_feasibility()
        self.assertEqual(len(violations), 1)
        self.assertIn("not enclosed by walls in either direction", violations[0])

    def test_missing_wall_on_one_side_spans_the_other_way(self):
        # 11.7 x 5.7 m with no bottom wall: the floor still spans 11.7 m between the side
        # walls, which is over the limit, so that span is what gets reported.
        body = (space_xml("Room", rect(15, 15, 1185, 585)) + wall_xml(rect(0, 0, 1200, 15))
                + wall_xml(rect(0, 0, 15, 600)) + wall_xml(rect(1185, 0, 1200, 600)))
        (violation,) = DesignValidator(mask_from(body)).check_structural_feasibility()
        self.assertIn("m between walls", violation)

    def test_validate_all_lists_every_violation(self):
        # Two small detached cells with a 12 m wide hall between them: every check fails.
        body = (space_xml("Hall", rect(15, 15, 1185, 1185)) + outer_walls(0, 0, 1200, 1200)
                + "".join(space_xml("Closet", rect(x + 15, 15, x + 185, 185)) + outer_walls(x, 0, x + 200, 200)
                          for x in (1400, 1700)))
        mask = mask_from(body)
        result = DesignValidator(mask, min_habitable_rooms=2).validate_all()
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 4)
        self.assertIn("not reachable", result[0])
        self.assertIn("not reachable", result[1])
        self.assertIn("habitable minimum", result[2])
        self.assertIn("unsupported span", result[3])

    def test_empty_plan(self):
        self.assertEqual(DesignValidator(np.zeros((3, 256, 256), np.uint8)).validate_all(), ["No rooms found in the plan"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = Path(d) / "good.png", Path(d) / "bad.png"
            save_mask(mask_from(two_rooms()), good)
            save_mask(mask_from(space_xml("LivingRoom", rect(15, 15, 1185, 1185)) + outer_walls(0, 0, 1200, 1200)), bad)
            ok = subprocess.run([sys.executable, "-m", "src.utils.validator", str(good)], cwd=PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "VALID"))
            flagged = subprocess.run([sys.executable, "-m", "src.utils.validator", str(bad), "--preview", str(Path(d) / "v.png")],
                                     cwd=PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual(flagged.returncode, 1, flagged.stderr)
            self.assertIn("1 violation(s)", flagged.stdout)
            self.assertTrue((Path(d) / "v.png").exists())


if __name__ == "__main__":
    unittest.main()
