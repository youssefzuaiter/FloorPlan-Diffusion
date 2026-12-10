import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from leakage_audit import iou_matrix, nearest, symmetries  # noqa: E402


def brute_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return 0.0 if union == 0 else inter / union


class LeakageAuditTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_iou_matches_brute_force(self):
        q = self.rng.integers(0, 2, (5, 60)).astype(np.float32)
        b = self.rng.integers(0, 2, (7, 60)).astype(np.float32)
        got = iou_matrix(q, b)
        want = np.array([[brute_iou(x, y) for y in b] for x in q])
        np.testing.assert_allclose(got, want, rtol=1e-6)

    def test_empty_masks_have_zero_iou(self):
        z = np.zeros((2, 10), np.float32)
        np.testing.assert_array_equal(iou_matrix(z, z), np.zeros((2, 2)))

    def test_symmetries_are_eight_distinct_or_equal_transforms(self):
        m = self.rng.integers(0, 2, (3, 16, 16)).astype(np.uint8)
        s = symmetries(m)
        self.assertEqual(s.shape, (8, 3, 16, 16))
        self.assertTrue(np.array_equal(s[0], m))
        for k in range(8):
            self.assertEqual(s[k].sum(), m.sum())  # same plan, same number of set pixels

    def test_rotated_copy_is_found_as_duplicate(self):
        m = self.rng.integers(0, 2, (3, 16, 16)).astype(np.uint8)
        bank = np.stack([self.rng.integers(0, 2, (3, 16, 16)).astype(np.uint8).reshape(-1) for _ in range(4)])
        bank[2] = m.reshape(-1)
        query = symmetries(np.rot90(m, 1, axes=(1, 2)).copy()).reshape(8, -1)
        best, row, pick = nearest(query, bank)
        self.assertAlmostEqual(float(best[0]), 1.0, places=5)
        self.assertEqual(int(row[0]), 2)

    def test_self_is_excluded_when_asked(self):
        bank = self.rng.integers(0, 2, (4, 3 * 8 * 8)).astype(np.uint8)
        query = symmetries(bank[1].reshape(3, 8, 8)).reshape(8, -1)
        best, row, _ = nearest(query, bank, exclude=np.array([1]))
        self.assertNotEqual(int(row[0]), 1)


if __name__ == "__main__":
    unittest.main()
