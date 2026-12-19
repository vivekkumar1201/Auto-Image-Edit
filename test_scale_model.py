import unittest

import numpy as np

from relocate import render_move
from scale_model import measure


class CalibrationTests(unittest.TestCase):
    def test_reverse_and_identity_even_on_border(self):
        depth = np.linspace(10, 1, 1200).reshape(30, 40)
        a, b = (0, 12), (39, 29)
        coefficients = (0.45, 0.55)
        self.assertEqual(measure(depth, a, a).scale(coefficients), 1)
        forward = measure(depth, a, b).scale(coefficients)
        reverse = measure(depth, b, a).scale(coefficients)
        self.assertAlmostEqual(forward * reverse, 1)

    def test_override_changes_width_without_changing_occlusion_depth(self):
        image = np.zeros((40, 50, 3), np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[5:10, 6:11] = 255
        depth = np.full(mask.shape, 10.0)
        depth[:, 30] = 4
        _, scale, footprint, visible, _ = render_move(
            image,
            mask,
            (30, 30),
            depth=depth,
            background=image,
            contact_depths=(5, 5),
            scale_override=2.0,
        )
        self.assertEqual(scale, 2.0)
        self.assertGreater((footprint > 0.5).sum(), 25)
        self.assertTrue(footprint[30, 30] and not visible[30, 30])
        self.assertGreater(visible[30, 31], 0)
