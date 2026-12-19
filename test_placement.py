import unittest

import cv2
import numpy as np

from placement import placement_geometry, SurfaceChoice


class SupportSelection(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((120, 160), 6., dtype=np.float32)
        self.mask = np.zeros(self.depth.shape, np.uint8)
        cv2.circle(self.mask, (25, 30), 6, 255, -1)
        self.depth[37:42, 21:30] = 9.
        self.drop = (100, 90)

    def test_clear_surface(self):
        _, source, target, method = placement_geometry(self.depth, self.mask, self.drop)
        self.assertEqual((source / target, method), (1.5, "Automatic support"))

    def test_two_surfaces_same_endpoint(self):
        self.depth[84:98, 96:105] = 3.
        with self.assertRaises(SurfaceChoice):
            placement_geometry(self.depth, self.mask, self.drop)
        for reference, expected in [((100, 92), 3.), ((111, 92), 6.)]:
            _, _, target, method = placement_geometry(self.depth, self.mask, self.drop, reference)
            self.assertAlmostEqual(target, expected, places=5)
            self.assertEqual(method, "Reference surface")

    def test_inclined_surface_reference(self):
        rows = np.indices(self.depth.shape)[0]
        depth = (1/(.1 + rows*.001)).astype(np.float32)
        _, _, target, _ = placement_geometry(depth, self.mask, self.drop, (104, 94))
        self.assertAlmostEqual(target, depth[90, 100], places=4)
