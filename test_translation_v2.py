"""Phase 4 unit tests for geometry/ and translation_v2/ on synthetic scenes with known geometry."""
import math
import unittest

import numpy as np

from geometry.horizon import ground_line, ground_line_with_cov, up_vector
from geometry.support import fit_plane, fuse_lines, line_scale, normalise, ransac_planes
from translation_v2.estimator import Config, Estimator
from translation_v2.fusion import Obs, clusters, fuse, product
from translation_v2.hypotheses import generate
from translation_v2.reliability import HeteroLinear

H, W, F = 288, 384, 320.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
KI = np.linalg.inv(K)


def plane_depth(n, d, far=80.0):
    """Depth map of plane n.X = d (camera frame x right, y down, z forward); `far` where the ray misses."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack((u, v, np.ones_like(u)), -1) @ KI.T
    t = d / (rays @ n)
    z = t * rays[..., 2]
    return np.where((t > 0) & (z < far), z, far)


def ground(pitch=0.12, height=1.5):
    up = up_vector(0.0, pitch)                 # GeoCalib convention: points up
    return -up, height                         # plane n.X = d with n = down, d = camera height


def scene(table=False):
    n, d = ground()
    z = plane_depth(n, d)
    if table:  # a nearer horizontal surface 0.6 m above the floor in the lower-right quadrant
        zt = plane_depth(n, d - 0.6)
        region = np.zeros_like(z, bool); region[190:, 230:] = True
        z = np.where(region & (zt < z), zt, z)
    return z


def box_mask(c, w=24, h=40):
    m = np.zeros((H, W), np.uint8)
    m[c[1] - h + 1:c[1] + 1, c[0] - w // 2:c[0] + w // 2 + 1] = 255
    return m


class Geometry(unittest.TestCase):
    def test_horizon_line_matches_plane_line(self):
        for pitch in (0.0, 0.12, -0.08):
            n, d = -up_vector(0.0, pitch), 1.5
            lam_plane = KI.T @ n / d
            lam_h = ground_line(0.0, pitch, F, W, H)
            np.testing.assert_allclose(lam_h / np.linalg.norm(lam_h), lam_plane / np.linalg.norm(lam_plane), atol=1e-12)
            self.assertGreater(lam_h @ (W / 2, H - 1, 1), 0)  # positive below the horizon

    def test_fit_plane_recovers_ground_and_scale(self):
        z = scene()
        u, v = np.meshgrid(np.arange(100, 300, 7), np.arange(192, 280, 7))  # below the horizon (row 182.6)
        pl = fit_plane(u.ravel(), v.ravel(), z[v.ravel(), u.ravel()], max(H, W))
        c, q = (150, 200), (250, 270)
        s, var = line_scale(pl.lam, pl.cov, c, q)
        self.assertAlmostEqual(s, math.log(z[c[1], c[0]] / z[q[1], q[0]]), places=6)
        self.assertLess(var, 1e-8)

    def test_ransac_separates_table_and_floor(self):
        z = scene(table=True)
        u, v = np.meshgrid(np.arange(180, 380, 5), np.arange(160, 288, 5))
        planes = ransac_planes(u.ravel(), v.ravel(), z[v.ravel(), u.ravel()], max(H, W), np.random.default_rng(1))
        self.assertGreaterEqual(len(planes), 2)
        lam_floor = KI.T @ ground()[0] / 1.5
        lam_table = KI.T @ ground()[0] / 0.9
        found = [min(np.linalg.norm(p.lam - t) / np.linalg.norm(t) for p in planes) for t in (lam_floor, lam_table)]
        self.assertLess(max(found), 1e-3)

    def test_fuse_lines_reduces_variance_and_keeps_constraint(self):
        rng = np.random.default_rng(3)
        lam = KI.T @ ground()[0] / 1.5
        c, q = (150.0, 200.0), (250.0, 270.0)
        ests = []
        for scale in (1e-3, 3e-3):
            cov = np.diag((scale * np.abs(lam) + 1e-12) ** 2)
            ests.append(normalise(lam + rng.multivariate_normal(np.zeros(3), cov), cov, c))
        lb, cov = fuse_lines(ests)
        self.assertAlmostEqual(lb @ (c[0], c[1], 1), 1.0, places=9)
        v = [line_scale(e[0], e[1], c, q)[1] for e in ests]
        self.assertLess(line_scale(lb, cov, c, q)[1], min(v))

    def test_line_scale_rejects_points_above_vanishing_line(self):
        lam = ground_line(0.0, 0.0, F, W, H)
        self.assertIsNone(line_scale(lam, np.eye(3) * 1e-12, (100, 200), (100, 100)))

    def test_horizon_covariance_propagation(self):
        lam, cov = ground_line_with_cov(0.0, 0.1, F, W, H, 0.01, 0.01, 5.0)
        self.assertEqual(cov.shape, (3, 3))
        self.assertTrue(np.all(np.linalg.eigvalsh(cov) >= -1e-15))


class Hypotheses(unittest.TestCase):
    def test_single_floor_all_hypotheses_agree_with_truth(self):
        z = scene()
        c, q = (150, 200), (250, 270)
        truth = math.log(z[c[1], c[0]] / z[q[1], q[0]])
        lam, cov = ground_line_with_cov(0.0, 0.12, F, W, H, 0.002, 0.002, 2.0)
        hyps, ctx = generate(z, box_mask(c), q, horizon=(lam, cov))
        names = {h.name for h in hyps}
        self.assertTrue({"H1", "H2", "H3", "H23"} <= names)
        for h in hyps:
            # H1 reads a 7x5 patch *below* each contact (baseline rule): biased low near the horizon.
            self.assertAlmostEqual(h.x, truth, delta=0.12 if h.name == "H1" else 0.03, msg=h.name)
        self.assertLess(next(h.x for h in hyps if h.name == "H1"), truth)
        self.assertAlmostEqual(ctx["dv"], (q[1] - c[1]) / H)

    def test_table_drop_yields_competing_surfaces(self):
        z = scene(table=True)
        c, q = (120, 200), (300, 240)  # source on the floor, drop where the table occludes the floor
        hyps, _ = generate(z, box_mask(c), q, rng=np.random.default_rng(0))
        xs = sorted({round(h.x, 2) for h in hyps if h.name == "H2"})
        floor = math.log(z[c[1], c[0]] / plane_depth(ground()[0], 1.5)[q[1], q[0]])
        table = math.log(z[c[1], c[0]] / z[q[1], q[0]])
        self.assertTrue(any(abs(x - table) < 0.03 for x in xs), xs)
        self.assertTrue(any(abs(x - floor) < 0.03 for x in xs), (xs, floor))


class Reliability(unittest.TestCase):
    def test_heterolinear_recovers_parameters(self):
        rng = np.random.default_rng(0)
        n = 4000
        y = rng.normal(0, 0.5, n); f = rng.normal(0, 1, n)
        sd = np.exp(0.5 * (-3 + 1.2 * f))
        x = 0.42 * y + 0.05 + rng.normal(0, 1, n) * sd
        m = HeteroLinear(ridge_w=1e-3).fit(np.column_stack((y, np.ones(n))), x, f[:, None])
        np.testing.assert_allclose(m.theta, [0.42, 0.05], atol=0.02)
        ratio = m.var(np.array([[1.0]]))[0] / m.var(np.array([[-1.0]]))[0]
        self.assertAlmostEqual(math.log(ratio), 2.4, delta=0.2)


class Fusion(unittest.TestCase):
    def test_product_matches_closed_form(self):
        obs = [Obs("a", 0.3, 0.5, 0.02, 0.01, "s"), Obs("b", 0.5, 1.0, 0.0, 0.04, "s")]
        m, v, _ = product((0.1, 0.2), obs)
        prec = 1 / 0.2 + sum(o.beta ** 2 / o.s2 for o in obs)
        mean = (0.1 / 0.2 + sum(o.beta * (o.x - o.b) / o.s2 for o in obs)) / prec
        self.assertAlmostEqual(v, 1 / prec, places=12)
        self.assertAlmostEqual(m, mean, places=12)

    def test_incompatible_surfaces_are_not_averaged(self):
        obs = [Obs("floor", 0.9, 1, 0, 0.001, "p0"), Obs("table", 0.2, 1, 0, 0.001, "p1")]
        cs = clusters((0.5, 1.0), obs)
        self.assertEqual(len(cs), 2)
        est = fuse((0.5, 1.0), obs, p_min=0.9)
        self.assertTrue(any(abs(est.log_scale - t) < 0.01 for t in (0.9, 0.2)))
        self.assertEqual(len(est.alternatives), 1)
        self.assertTrue(est.abstain)  # two equally supported surfaces: ask the user

    def test_softmax_inverse_variance_special_case(self):
        obs = [Obs("a", 0.30, 1, 0, 0.04, "s"), Obs("b", 0.36, 1, 0, 0.09, "s")]
        est = fuse((0.0, 1e9), obs)
        w = np.array([1 / 0.04, 1 / 0.09]); w /= w.sum()
        self.assertAlmostEqual(est.log_scale, w @ [0.30, 0.36], places=6)


class EstimatorEndToEnd(unittest.TestCase):
    def test_learns_compression_and_beats_raw_ratio(self):
        from translation_v2.hypotheses import Hypothesis
        rng = np.random.default_rng(5)

        def record():
            y = rng.normal(0.1, 0.45)
            x = 0.42 * y + rng.normal(0, 0.15)
            g = rng.normal(0, 0.1, 4)  # drag geometry independent of y: the prior cannot see the answer
            ctx = dict(dv=g[0], du=g[1], adv=abs(g[0]), adu=abs(g[1]), bbox_h=0.2 + g[2] / 10, truncated=0.0,
                       edge_c=0.0, edge_q=0.0, src_row=0.5 + g[3] / 10, dst_row=0.6)
            return [Hypothesis("H1", x, 0.01, "local", {"log_raw_var": -4.6})], ctx, y

        train, test = [record() for _ in range(600)], [record() for _ in range(400)]
        est = Estimator(Config(types=("H1",))).fit(train)
        inversion = Estimator(Config(types=("H1",), use_prior=False)).fit(train)
        self.assertAlmostEqual(est.models["H1"].theta[0], 0.42, delta=0.05)
        err = lambda e: np.mean([abs(e.predict(h, c).log_scale - y) for h, c, y in test])
        err_raw = np.mean([abs(h[0].x - y) for h, c, y in test])
        # Eq. (6): with compression, the prior-shrunk posterior beats both the raw ratio and pure inversion.
        self.assertLess(err(est), err_raw)
        self.assertLess(err(est), err(inversion))


if __name__ == "__main__":
    unittest.main()


def test_conformal_calibrator_covers_heteroscedastic_noise():
    from translation_v2.calibration import Calibrator
    rng = np.random.default_rng(3)
    f = rng.uniform(-1, 1, (4000, 2)); sd = np.exp(0.8 * f[:, 0]); e = rng.normal(0, sd)
    c = Calibrator().fit(f[:2000], e[:2000])
    s = c.sd(f[2000:])
    assert np.corrcoef(np.log(s), np.log(sd[2000:]))[0, 1] > 0.95
    lo, hi = c.interval(np.zeros(2000), f[2000:], 0.1)
    cov = np.mean((lo <= e[2000:]) & (e[2000:] <= hi))
    assert 0.87 < cov < 0.93
