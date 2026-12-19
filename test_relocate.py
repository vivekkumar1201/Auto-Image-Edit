import unittest

import cv2
import numpy as np

from relocate import move, segment


class Relocation(unittest.TestCase):
    def setUp(self):
        self.photo = np.full((160, 240, 3), 60, np.uint8)
        cv2.circle(self.photo, (40, 50), 10, (10, 100, 240), -1)
        self.mask = (self.photo[:, :, 2] > 200).astype(np.uint8)*255

    def test_floor(self):
        mask = segment(self.photo, (25, 35, 31, 31))
        result, scale = move(self.photo, mask, (150, 100), horizon=20)
        self.assertEqual(scale, 2)
        self.assertLess(result[50, 40, 2], 80)
        self.assertGreater(result[80, 150, 2], 220)
        np.testing.assert_array_equal(result[:, 200:], self.photo[:, 200:])

    def test_near_occluder(self):
        depth = np.full(self.mask.shape, 8.)
        depth[:, 100:] = 4
        depth[:95, 147:153] = 2
        result, scale = move(self.photo, self.mask, (150, 100), depth=depth)
        self.assertEqual(scale, 2)
        self.assertEqual(result[80, 150, 2], 60)
        self.assertEqual(result[80, 160, 2], 240)

    def test_overlap_and_reverse(self):
        result, scale = move(self.photo, self.mask, (40, 40), horizon=20)
        self.assertEqual(scale, 0.5)
        self.assertEqual(result[35, 40, 2], 240)

    def test_invalid_depth(self):
        with self.assertRaises(ValueError):
            move(self.photo, self.mask, (80, 90), depth=np.zeros(self.mask.shape))
