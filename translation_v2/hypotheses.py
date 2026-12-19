"""Scale hypotheses (docs/v2/FORMULATION.md section 5.1). Inputs: depth, source mask, drop q. No ground truth.

Each Hypothesis reports an observation x of y = log s, a raw variance from its own geometry, a surface key
(hypotheses with the same key claim the same destination support) and reliability features.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from geometry.support import fit_plane, fuse_lines, line_scale, margin, normalise, ransac_planes
from scale_model import anchor


@dataclass
class Hypothesis:
    name: str            # "H1", "H2", "H3", "H23"
    x: float             # observed log-scale
    var: float           # raw variance from the hypothesis' own error propagation
    surface: str         # destination-support key
    features: dict = field(default_factory=dict)


def _patch(depth, mask, p, half_w=3, rows=5):
    """Median and robust spread of positive depth in the 7x5 patch below p (as scale_model.endpoint_depth)."""
    x, y = p
    sl = np.s_[y:y + rows, max(0, x - half_w):x + half_w + 1]
    z = depth[sl]
    ok = np.isfinite(z) & (z > 0)
    if mask is not None:
        ok &= mask[sl] == 0
    z = z[ok]
    if z.size < 4:
        z = depth[sl][np.isfinite(depth[sl]) & (depth[sl] > 0)]
    if not z.size:
        return None
    med = float(np.median(z))
    mad = float(np.median(np.abs(np.log(z) - np.log(med)))) * 1.4826
    return med, mad, int(z.size)


def _edge(depth, p, r=3):
    """Largest |grad log Z| (per pixel) in a (2r+1)^2 window: proximity to a depth discontinuity."""
    h, w = depth.shape
    x, y = p
    win = np.log(np.clip(depth[max(0, y - r - 1):min(h, y + r + 2), max(0, x - r - 1):min(w, x + r + 2)], 1e-6, None))
    if win.shape[0] < 2 or win.shape[1] < 2:
        return 0.0
    gy, gx = np.gradient(win)
    return float(np.max(np.hypot(gx, gy)))


def _samples(depth, mask, c, q, radius):
    """Support samples: strips beside the drag (inner and outer offsets) and patches around both contacts."""
    h, w = depth.shape
    pts = []
    for side in (-1, 1):
        for offset in (0.0, 1.5):
            dx, dy = np.meshgrid(side * (offset + np.linspace(0.45, 1.55, 6)) * radius,
                                 np.linspace(0.15, 1.35, 5) * radius)
            xy = np.linspace(c, q, 17)[:, None, :] + np.column_stack((dx.ravel(), dy.ravel()))
            pts.append(xy.reshape(-1, 2))
    for p in (c, q):
        gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, 9) * radius, np.linspace(-0.5, 1.5, 7) * radius)
        pts.append(np.column_stack((gx.ravel() + p[0], gy.ravel() + p[1])))
    xy = np.rint(np.concatenate(pts)).astype(int)
    ok = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < w) & (xy[:, 1] < h)
    xy = np.unique(xy[ok], axis=0)
    u, v = xy[:, 0], xy[:, 1]
    z = depth[v, u]
    keep = (mask[v, u] == 0) & np.isfinite(z) & (z > 0)
    return u[keep].astype(float), v[keep].astype(float), z[keep].astype(float)


def context(depth, mask, q):
    """Drag-geometry features for the prior and the reliability models (no image content, no truth)."""
    h, w = depth.shape
    x, y, bw, bh = cv2.boundingRect(mask)
    c = anchor(mask)
    return dict(dv=(q[1] - c[1]) / h, du=(q[0] - c[0]) / w, adv=abs(q[1] - c[1]) / h, adu=abs(q[0] - c[0]) / w,
                bbox_h=bh / h, bbox_w=bw / w, src_row=c[1] / h, dst_row=q[1] / h,
                truncated=float(y + bh >= h - 1 or x <= 0 or x + bw >= w - 1),
                edge_c=_edge(depth, c), edge_q=_edge(depth, q))


def generate(depth, mask, q, rng=None, horizon=None, near=1.5):
    """Return (hypotheses, context). horizon: optional (lam, cov) of the calibrated ground line."""
    rng = rng or np.random.default_rng(0)
    h, w = depth.shape
    c = anchor(mask)
    q = (int(q[0]), int(q[1]))
    ctx = context(depth, mask, q)
    out = []
    if c == q:
        return [Hypothesis("H1", 0.0, 1e-6, "identity", {})], ctx
    ps, pq = _patch(depth, mask, c), _patch(depth, None, q)
    if ps and pq:
        x = np.log(ps[0] / pq[0])
        var = (ps[1] ** 2 / ps[2] + pq[1] ** 2 / pq[2]) * np.pi / 2 + 1e-4
        out.append(Hypothesis("H1", float(x), float(var), "local",
                              dict(log_raw_var=float(np.log(var)), spread_c=ps[1], spread_q=pq[1])))
    radius = max(4, round(0.045 * min(h, w)))
    u, v, z = _samples(depth, mask, c, q, radius)
    planes = ransac_planes(u, v, z, max(h, w), rng) if len(z) >= 40 else []

    def near_count(pl, p):
        if pl.support is None or not len(pl.support):
            return 0
        return int((np.hypot(pl.support[:, 0] - p[0], pl.support[:, 1] - p[1]) < near * radius).sum())

    src = max(planes, key=lambda pl: near_count(pl, c), default=None)
    if src is not None and near_count(src, c) < 6:
        src = None
    for k, pl in enumerate(planes):
        same = pl is src
        # The source support is always continued to q (it may be hidden there by a nearer surface);
        # other planes are destination candidates only if they are observed near q.
        if near_count(pl, q) < 6 and not same:
            continue
        feats = dict(inlier=pl.inlier_fraction, residual=pl.residual, n=pl.n, same_plane=float(same),
                     margin_q=margin(pl.lam, q) / max(h, w), margin_c=margin(pl.lam, c) / max(h, w),
                     support_q=near_count(pl, q), support_c=near_count(pl, c))
        if same:
            r = line_scale(pl.lam, pl.cov, c, q)
            if r is None:
                continue
            x, var = r
        else:
            mq = float(pl.lam @ (q[0], q[1], 1.0))
            if mq <= 0 or not ps:
                continue
            zs = src.depth(c) if src is not None else ps[0]
            var_s = (float(np.array([c[0], c[1], 1.0]) @ src.cov @ np.array([c[0], c[1], 1.0])) * zs ** 2
                     if src is not None else ps[1] ** 2 / ps[2] * np.pi / 2)
            x = float(np.log(zs * mq))
            var = float(np.array([q[0], q[1], 1.0]) @ pl.cov @ np.array([q[0], q[1], 1.0])) / mq ** 2 + var_s
        feats["log_raw_var"] = float(np.log(var + 1e-12))
        out.append(Hypothesis("H2", float(x), float(var + 1e-6), f"plane{k}", feats))
    if horizon is not None:
        lam_h, cov_h = horizon
        r = line_scale(lam_h, cov_h, c, q)
        if r is not None:
            # Gate features (FORMULATION section 4; pre-registered in docs/v2/PREREGISTRATION.md): the horizon rule
            # holds when c and q lie on one horizontal surface. horizon_dev = |row of the source plane's vanishing
            # line - row of the horizon| at the centre column / image height (inf without a source plane);
            # src_support_q = source-plane inliers near q.
            def _row(lam):
                return -(lam[0] * w / 2 + lam[2]) / lam[1] if abs(lam[1]) > 1e-12 else np.inf
            dev = abs(_row(src.lam) - _row(lam_h)) / h if src is not None else np.inf
            gate = dict(horizon_dev=float(min(dev, 1e3)),
                        src_support_q=float(near_count(src, q)) if src is not None else 0.0)
            out.append(Hypothesis("H3", r[0], r[1] + 1e-6, "ground",
                                  dict(log_raw_var=float(np.log(r[1] + 1e-12)),
                                       margin_q=margin(lam_h, q) / max(h, w), margin_c=margin(lam_h, c) / max(h, w),
                                       **gate)))
            if src is not None:
                a, b = normalise(src.lam, src.cov, c), normalise(lam_h, cov_h, c)
                if a and b:
                    lb, cov = fuse_lines([a, b])
                    r2 = line_scale(lb, cov, c, q)
                    if r2 is not None:
                        # Same source plane and horizon as H3, hence the same gate features (Amendment 2, A2.1:
                        # without them the gate rejected every H23).
                        out.append(Hypothesis("H23", r2[0], r2[1] + 1e-6, "ground",
                                              dict(log_raw_var=float(np.log(r2[1] + 1e-12)), **gate)))
    return out, ctx
