import unittest

import numpy as np
from translation import Motion, Solution, estimate, solve, conditioned


class TranslationTests(unittest.TestCase):
    def test_nonflat_projection_against_independent_camera(self):
        k = np.array([[300, 0, 120], [0, 290, 90], [0, 0, 1.0]])
        move = Motion((60, 120), (130, 180), 6.0, 3.0, "test")
        xyz = np.array([[-1.2, 30 * 6 / 290, 6], [-1.5, 0.2, 5.4], [0.2, 0.3, 7.0]])

        def project(points):
            homogeneous = points @ k.T
            return homogeneous[:, :2] / homogeneous[:, 2:]

        delta = move.vector(k)
        self.assertAlmostEqual(delta[2], -3.0)
        for t in (0, 0.25, 0.5, 1):
            expected = project(xyz + t * delta)
            actual = move.project(project(xyz), xyz[:, 2] / 6, t)
            np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(move.project(move.source), move.target)
        self.assertAlmostEqual(move.path()[2]["scale"], 4 / 3)
        with self.assertRaises(ValueError):
            move.project(move.source, 0.45)
        with self.assertRaises(ValueError):
            move.vector(np.zeros((3, 3)))

    def test_same_plane_behind_thin_obstruction(self):
        y, x = np.mgrid[:240, :320]
        depth = 1 / (0.1 + 0.001 * y + 0.0001 * x)
        mask = np.zeros_like(depth, np.uint8)
        mask[70:121, 140:181] = 255
        p, q = (160, 120), (160, 200)
        ratio = depth[120, 160] / depth[200, 160]
        depth[198:206, 157:164] = 1.0
        evidence = estimate(depth, mask, q)
        solution = solve(evidence, 240, (0.57, 0.54))
        self.assertTrue(evidence.reliable())
        self.assertEqual(solution.motion.mode, "Surface behind nearer depth")
        self.assertAlmostEqual(solution.motion.scale, ratio)
        rescaled = solve(estimate(7 * depth, mask, q), 240, (0.57, 0.54))
        self.assertAlmostEqual(solution.motion.axial, rescaled.motion.axial)
        identity = solve(estimate(depth, mask, p), 240, (0.57, 0.54))
        self.assertEqual(conditioned(identity, depth.shape, 0.5).motion.scale, 1)

    def test_unobservable_and_wrong_direction(self):
        depth = np.ones((80, 100))
        mask = np.zeros((80, 100), np.uint8)
        mask[20:40, :3] = 255
        evidence = estimate(depth, mask, (0, 65))
        self.assertFalse(evidence.reliable())
        m = Motion((10, 65), (20, 35), 2.0, 6.0, "receding")
        base = Solution(m, 6.0, False)
        near = conditioned(base, depth.shape, 0.5)
        self.assertGreater(near.motion.scale, 1)
        self.assertEqual(near.visibility_z, 6.0)
        np.testing.assert_allclose(near.motion.project(m.source), m.target)
