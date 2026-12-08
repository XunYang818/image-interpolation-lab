import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from interpolation import bilinear_resize, restore, scores
from run import line_mask, random_masks


class InterpolationTests(unittest.TestCase):
    def test_resize_integer_and_half_positions(self):
        a = np.array([[10, 40], [50, 80]], dtype=np.uint8)
        actual = bilinear_resize(a, 3, 3)
        np.testing.assert_allclose(actual, [[10, 25, 40], [30, 45, 60], [50, 65, 80]])

    def test_resize_single_axis(self):
        expected = np.array([[2, 3, 4, 5, 6]])
        np.testing.assert_allclose(bilinear_resize(np.array([[2, 6]]), 1, 5), expected)

    def test_bilinear_rectangle(self):
        y, x = np.indices((7, 8))
        a = np.repeat((13 + 2*x + 3*y + x*y)[..., None], 3, axis=2).astype(np.uint8)
        mask = np.zeros(a.shape[:2], bool)
        mask[3, 3] = True
        damaged = a.copy()
        damaged[mask] = 0
        self.assertEqual(int(restore(damaged, mask)["bilinear"][3, 3, 0]), int(a[3, 3, 0]))

    def test_bilinear_searches_past_nearest_rows(self):
        damaged = np.zeros((9, 70, 3), dtype=np.uint8)
        mask = np.ones(damaged.shape[:2], dtype=bool)
        for row, col, value in [(2, 63, 12), (2, 65, 20), (6, 63, 36), (6, 65, 44),
                                (3, 62, 200), (3, 67, 200), (5, 61, 200), (5, 66, 200)]:
            mask[row, col] = False
            damaged[row, col] = value
        output = restore(damaged, mask)["bilinear"]
        np.testing.assert_array_equal(output[4, 64], [28, 28, 28])

    def test_known_unchanged_and_missing_values_never_consumed(self):
        rng = np.random.default_rng(18)
        a = rng.integers(0, 256, (20, 25, 3), dtype=np.uint8)
        for percent, mask in random_masks(a.shape[:2], rng):
            b, c = a.copy(), a.copy()
            b[mask], c[mask] = 0, 255
            first, second = restore(b, mask), restore(c, mask)
            self.assertEqual(mask.sum(), int(a.shape[0]*a.shape[1]*percent/100))
            for method in first:
                np.testing.assert_array_equal(first[method][~mask], a[~mask])
                np.testing.assert_array_equal(first[method], second[method])

    def test_rbf_constant_ninety_percent_missing(self):
        a = np.full((10, 11, 3), (10, 30, 70), dtype=np.uint8)
        _, mask = list(random_masks(a.shape[:2], np.random.default_rng(4)))[-1]
        a[mask] = 0
        for b in restore(a, mask).values():
            np.testing.assert_array_equal(b[mask], np.tile([10, 30, 70], (mask.sum(), 1)))

    def test_metrics(self):
        a = np.full((12, 13, 3), 70, dtype=np.uint8)
        self.assertEqual(scores(a, a), (1.0, 0.0))
        b = a.copy()
        b[5, 5, :2] = [67, 66]
        ssim, l2 = scores(a, b)
        self.assertEqual(l2, 5.0)
        self.assertLess(ssim, 1.0)

    def test_reproducibility(self):
        a = line_mask((50, 63), np.random.default_rng(7))
        b = line_mask((50, 63), np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(0 < a.sum() < a.size)
        masks = [mask for _, mask in random_masks(a.shape, np.random.default_rng(8))]
        for lower, upper in zip(masks, masks[1:]):
            self.assertFalse((lower & ~upper).any())


if __name__ == "__main__":
    unittest.main()
