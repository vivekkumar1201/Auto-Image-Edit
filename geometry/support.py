"""Support surfaces as inverse-depth planes and apparent scale from their vanishing lines.

Implements docs/v2/FORMULATION.md section 3:
  Prop. 1  1/Z(p) = lam . p~ on a plane            (fit_plane, ransac_planes)
  Prop. 2  s = lam.q~ / lam.c~ (same plane)        (line_scale)
  Eq. (5)  Var(log s) = g' Sigma g                 (line_scale)
  Line fusion in the normalised space lam.c~ = 1   (normalise, fuse_lines)
Pixel coordinates are (u, v) = (column, row) at the working resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CAUCHY = 0.04  # relative inverse-depth residual scale, as translation.fit_strip


@dataclass(frozen=True)
class Plane:
    lam: np.ndarray            # (3,) with 1/Z = lam . (u, v, 1)
    cov: np.ndarray            # (3, 3) covariance of lam
    inlier_fraction: float     # weighted share of samples with |relative residual| < 0.08
    residual: float            # weighted RMS relative residual
    n: int                     # samples used
    support: np.ndarray = field(repr=False, default=None)  # (n, 2) pixel coordinates of inliers

    def depth(self, p):
        v = float(self.lam @ (p[0], p[1], 1.0))
        return 1.0 / v if v > 0 else np.inf


def _design(u, v, scale):
    return np.column_stack((u / scale, v / scale, np.ones_like(u, dtype=float)))


def fit_plane(u, v, z, scale, iters=6, cauchy=CAUCHY, weights=None):
    """Cauchy-IRLS fit of 1/Z = lam.(u, v, 1) on relative residuals z*lam.d - 1. Returns Plane or None."""
    u, v, z = (np.asarray(a, float) for a in (u, v, z))
    ok = np.isfinite(z) & (z > 0)
    u, v, z = u[ok], v[ok], z[ok]
    if len(z) < 12:
        return None
    d = _design(u, v, scale)
    a = d * z[:, None]
    w = np.ones(len(z)) if weights is None else np.asarray(weights, float)[ok]
    for _ in range(iters):
        sw = np.sqrt(w)
        coef, _, rank, _ = np.linalg.lstsq(a * sw[:, None], sw, rcond=None)
        if rank < 3:
            return None
        r = a @ coef - 1
        w = 1 / np.sqrt(1 + (r / cauchy) ** 2)
    ata = (a * w[:, None]).T @ a
    try:
        inv = np.linalg.inv(ata)
    except np.linalg.LinAlgError:
        return None
    dof = max(w.sum() - 3, 1.0)
    sigma2 = float((w * r ** 2).sum() / dof)
    t = np.diag([1 / scale, 1 / scale, 1.0])  # normalised design -> pixel units
    lam = t @ coef
    cov = t @ (sigma2 * inv) @ t
    inl = np.abs(r) < 0.08
    return Plane(lam, cov, float((w * inl).sum() / w.sum()), float(np.sqrt(sigma2)), int(len(z)),
                 np.column_stack((u[inl], v[inl])))


def ransac_planes(u, v, z, scale, rng, max_planes=3, threshold=0.06, trials=200, min_inliers=40):
    """Sequential RANSAC for competing supports, each refined by fit_plane on its inliers."""
    u, v, z = (np.asarray(a, float) for a in (u, v, z))
    keep = np.isfinite(z) & (z > 0)
    u, v, z = u[keep], v[keep], z[keep]
    planes = []
    remaining = np.arange(len(z))
    for _ in range(max_planes):
        if len(remaining) < min_inliers:
            break
        a = _design(u[remaining], v[remaining], scale) * z[remaining, None]
        best = None
        for _ in range(trials):
            pick = rng.choice(len(remaining), 3, replace=False)
            try:
                coef = np.linalg.solve(a[pick], np.ones(3))
            except np.linalg.LinAlgError:
                continue
            inl = np.abs(a @ coef - 1) < threshold
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_inliers:
            break
        idx = remaining[best]
        plane = fit_plane(u[idx], v[idx], z[idx], scale)
        if plane is None:
            break
        planes.append(plane)
        remaining = remaining[~best]
    return planes


def line_scale(lam, cov, c, q):
    """Prop. 2 and Eq. (5): log s = log(lam.q~) - log(lam.c~), with delta-method variance.

    Returns None unless both points lie on the positive side of the vanishing line.
    """
    cq, cc = np.array([q[0], q[1], 1.0]), np.array([c[0], c[1], 1.0])
    mq, mc = float(lam @ cq), float(lam @ cc)
    if mq <= 0 or mc <= 0:
        return None
    g = cq / mq - cc / mc
    return float(np.log(mq / mc)), float(g @ cov @ g)


def margin(lam, p):
    """Signed distance in pixels from p to the vanishing line lam.p~ = 0."""
    return float(lam @ (p[0], p[1], 1.0)) / float(np.hypot(lam[0], lam[1]) + 1e-300)


def normalise(lam, cov, c):
    """Map lam to lam_bar = lam / lam.c~ (so lam_bar.q~ = s) and propagate the covariance."""
    cc = np.array([c[0], c[1], 1.0])
    m = float(lam @ cc)
    if m <= 0:
        return None
    lb = lam / m
    j = (np.eye(3) - np.outer(lb, cc)) / m
    return lb, j @ cov @ j.T


def fuse_lines(estimates):
    """Information-form fusion of normalised lines that share the constraint lam_bar.c~ = 1.

    Each covariance is singular along c~, so pseudo-inverses act in the common 2-D subspace.
    """
    info = sum(np.linalg.pinv(cv, rcond=1e-10) for _, cv in estimates)
    vec = sum(np.linalg.pinv(cv, rcond=1e-10) @ lb for lb, cv in estimates)
    cov = np.linalg.pinv(info, rcond=1e-10)
    lb = cov @ vec
    # Restore the exact constraint component (pinv solution has none along the null direction).
    ref = estimates[0][0]
    null = ref - np.linalg.pinv(info, rcond=1e-10) @ (info @ ref)
    return lb + null, cov
