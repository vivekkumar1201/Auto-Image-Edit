"""Numerical checks of every identity used in docs/v2/FORMULATION.md (Phase 3). No models, no data."""
import math
import unittest

import numpy as np

RNG = np.random.default_rng(0)
K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
KI = np.linalg.inv(K)


def backproject(p, z):
    return z * (KI @ np.array([p[0], p[1], 1.0]))


def project(X):
    x = K @ X
    return x[:2] / x[2]


def plane_line(n, d):
    """Plane n.X = d. Returns lambda with 1/Z(u,v) = lambda . (u, v, 1)  (Prop. 1)."""
    return (KI.T @ n) / d


class Formulation(unittest.TestCase):
    def setUp(self):
        n = np.array([0.0, -math.cos(0.15), math.sin(0.15)])  # ground plane, camera tilted 0.15 rad
        self.n, self.d = n / np.linalg.norm(n), -1.4             # camera 1.4 m above ground (y down)
        self.lam = plane_line(self.n, self.d)

    def ground_point(self, p):
        ray = KI @ np.array([p[0], p[1], 1.0])
        return ray * (self.d / (self.n @ ray))  # Z component = depth

    def test_prop1_inverse_depth_affine_on_plane(self):
        for _ in range(50):
            p = RNG.uniform([0, 260], [640, 480])
            Z = self.ground_point(p)[2]
            self.assertAlmostEqual(1 / Z, self.lam @ [p[0], p[1], 1], places=10)

    def test_prop2_plane_ratio_depends_only_on_vanishing_line(self):
        cs, q = np.array([300.0, 300]), np.array([350.0, 450])
        true_s = self.ground_point(cs)[2] / self.ground_point(q)[2]
        for c in (1e-3, 1.0, 37.0):  # any rescaling of lambda (metric depth scale unknown)
            l = c * self.lam
            self.assertAlmostEqual((l @ [*q, 1]) / (l @ [*cs, 1]), true_s, places=10)

    def test_cor1_horizon_rule_is_level_camera_special_case(self):
        n = np.array([0.0, -1.0, 0.0])  # level camera: horizon is the row v = cy
        lam = plane_line(n, -1.4)
        vh = 240.0
        self.assertAlmostEqual(lam[0], 0.0, places=12)
        self.assertAlmostEqual(-lam[2] / lam[1], vh, places=9)
        cs, q = np.array([100.0, 300]), np.array([500.0, 420])
        s_plane = (lam @ [*q, 1]) / (lam @ [*cs, 1])
        self.assertAlmostEqual(s_plane, (q[1] - vh) / (cs[1] - vh), places=10)

    def test_cor1_tilted_camera_uses_signed_distance_to_vanishing_line(self):
        cs, q = np.array([300.0, 300]), np.array([350.0, 450])
        dist = lambda p: (self.lam @ [*p, 1]) / np.linalg.norm(self.lam[:2])
        true_s = self.ground_point(cs)[2] / self.ground_point(q)[2]
        self.assertAlmostEqual(dist(q) / dist(cs), true_s, places=10)

    def test_prop3_power_law_depth_compresses_log_ratio(self):
        beta, c = 0.42, 0.7
        zs, zt = RNG.uniform(1, 20, 100), RNG.uniform(1, 20, 100)
        warp = lambda z: math.exp(c) * z ** beta
        for a, b in zip(zs, zt):
            self.assertAlmostEqual(math.log(warp(a) / warp(b)), beta * math.log(a / b), places=10)

    def test_prop4_planar_cutout_scale_error(self):
        # A point at depth Zs(1+eps) on a rigidly translated object scales by Zs(1+eps)/(Zt+Zs*eps).
        for s in (1.2, 2.0, 4.0):
            for eps in (0.01, 0.05):
                exact = (1 + eps) / (1 / s + eps) / s
                self.assertAlmostEqual(exact, (1 + eps) / (1 + s * eps), places=12)
                # Exact remainder of the first-order approximation 1 - (s-1)eps.
                self.assertAlmostEqual(exact - (1 - (s - 1) * eps), s * (s - 1) * eps ** 2 / (1 + s * eps), places=12)

    def test_prop5_camera_translation_layer_scale(self):
        k, zf = 2.0, 3.0
        delta = (k - 1) * zf
        rho = lambda z: k * z / (z + delta)
        self.assertAlmostEqual(rho(zf), 1.0)
        X = np.array([0.4, 0.2, 7.0])
        moved = np.array([X[0], X[1], X[2] + delta])
        K2 = K.copy(); K2[0, 0] *= k; K2[1, 1] *= k
        p2 = (K2 @ moved)[:2] / (K2 @ moved)[2] - K[:2, 2]
        p1 = project(X) - K[:2, 2]
        np.testing.assert_allclose(p2, rho(X[2]) * p1, rtol=1e-12)

    def test_prop5_object_translation_is_single_layer_case(self):
        zs, zt = 8.0, 3.0
        X = backproject((200.0, 300.0), zs)
        q = np.array([260.0, 420.0])
        Xt = backproject(q, zt)
        offset = np.array([0.3, -0.5, 0.0])  # a second point on the same fronto-parallel object
        a, b = project(X + offset), project(X)
        a2, b2 = project(Xt + offset), project(Xt)
        np.testing.assert_allclose(a2 - b2, (zs / zt) * (a - b), rtol=1e-12)

    def test_mpi_log_snapping_bound(self):
        zmin, zmax, L = 1.0, 4.15, 4
        g = math.log(zmax / zmin) / L
        centers = zmin * np.exp(g * (np.arange(L) + 0.5))
        snap = lambda z: centers[np.argmin(abs(np.log(z) - np.log(centers)))]
        worst = 0.0
        for a, b in RNG.uniform(zmin, zmax, (5000, 2)):
            worst = max(worst, abs(math.log(snap(a) / snap(b)) - math.log(a / b)))
        self.assertLessEqual(worst, g + 1e-12)
        self.assertGreater(worst, 0.9 * g)

    def test_delta_method_plane_ratio_variance(self):
        cs, q = np.array([300.0, 380]), np.array([350.0, 460])
        P = np.array([[*q, 1.0], [*cs, 1.0]])
        lam = self.lam
        self.assertTrue((P @ lam > 0).all())
        S = np.diag((0.003 * np.abs(lam) + 1e-9) ** 2)  # 0.3% noise; first order fails near the vanishing line
        g = P[0] / (lam @ P[0]) - P[1] / (lam @ P[1])
        pred = g @ S @ g
        draws = RNG.multivariate_normal(lam, S, 200000)
        mc = np.var(np.log((draws @ P[0]) / (draws @ P[1])))
        self.assertAlmostEqual(mc / pred, 1.0, delta=0.03)

    def test_gaussian_fusion_and_shrinkage(self):
        mu = np.array([0.30, 0.45, 0.10]); var = np.array([0.04, 0.09, 0.25])
        w = (1 / var) / np.sum(1 / var)
        # Inverse-variance weights equal a softmax of g_i = -log var_i.
        np.testing.assert_allclose(w, np.exp(-np.log(var)) / np.exp(-np.log(var)).sum())
        # Posterior mean with prior N(m0, tau2) and compressed observation x = beta*y + noise.
        beta, s2, tau2, m0, x = 0.42, 0.075, 0.39, 0.0, 0.3
        k = beta * tau2 / (beta ** 2 * tau2 + s2)
        ys = RNG.normal(m0, math.sqrt(tau2), 400000)
        xs = beta * ys + RNG.normal(0, math.sqrt(s2), ys.size)
        sel = abs(xs - x) < 0.01
        self.assertAlmostEqual(ys[sel].mean(), m0 + k * (x - beta * m0), delta=0.02)


    def test_error_propagation(self):
        """Manuscript Sec. III-C: first-order propagation of depth and horizon errors into y = log s."""
        # H1: relative depth errors enter as their difference; a common factor cancels exactly.
        zc, zq, ec, eq = 2.0, 3.1, 0.03, -0.02
        y_true = math.log(zc / zq)
        y_hat = math.log(zc * (1 + ec) / (zq * (1 + eq)))
        self.assertAlmostEqual(y_hat - y_true, ec - eq, delta=2e-3)
        self.assertAlmostEqual(math.log(zc * 1.7 / (zq * 1.7)), y_true, places=12)
        # H3: dy/dv_h = 1/(v_c - v_h) - 1/(v_q - v_h); dy/dv_c = -1/(v_c - v_h); dy/dv_q = 1/(v_q - v_h).
        y = lambda vq, vc, vh: math.log((vq - vh) / (vc - vh))
        vq, vc, vh, h = 140.0, 200.0, 100.0, 1e-4
        self.assertAlmostEqual((y(vq, vc, vh + h) - y(vq, vc, vh - h)) / (2 * h), 1 / (vc - vh) - 1 / (vq - vh), places=6)
        self.assertAlmostEqual((y(vq, vc + h, vh) - y(vq, vc - h, vh)) / (2 * h), -1 / (vc - vh), places=6)
        self.assertAlmostEqual((y(vq + h, vc, vh) - y(vq - h, vc, vh)) / (2 * h), 1 / (vq - vh), places=6)
        # The horizon sensitivity grows without bound as the drop approaches the horizon.
        self.assertGreater(abs(1 / (vc - vh) - 1 / (101.0 - vh)), 50 * abs(1 / (vc - vh) - 1 / (vq - vh)))

if __name__ == "__main__":
    unittest.main()
