"""Infer a contact displacement from a drop point with an unknown axial coordinate."""

from dataclasses import dataclass
import math

import numpy as np

from scale_model import anchor, measure


@dataclass(frozen=True)
class Motion:
    source: tuple
    target: tuple
    source_z: float
    target_z: float
    mode: str

    @property
    def scale(self):
        return self.source_z / self.target_z

    @property
    def axial(self):
        """Signed optical-axis displacement divided by source depth."""
        return self.target_z / self.source_z - 1

    def vector(self, intrinsics):
        """Displacement in camera coordinates, in the input depth map's units."""
        k = np.asarray(intrinsics, dtype=float)
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or not np.allclose(k[2], [0, 0, 1])
            or min(k[0, 0], k[1, 1]) <= 0
            or k[1, 0] != 0
        ):
            raise ValueError("Use a pinhole calibration matrix at working resolution")
        p = np.array([*self.source, 1.0])
        q = np.array([*self.target, 1.0])
        return np.linalg.solve(k, self.target_z * q - self.source_z * p)

    def project(self, pixels, relative_depth=1.0, fraction=1.0):
        """Translate rigid points at Z/Zs along the same straight 3D path."""
        rho = np.asarray(relative_depth, float)
        if not 0 <= fraction <= 1 or np.any(rho <= 0) or not np.isfinite(rho).all():
            raise ValueError("Require positive relative depths and a fraction in [0, 1]")
        denom = rho + fraction * self.axial
        if np.any(denom <= 0):
            raise ValueError("A translated point reaches the camera plane")
        delta = np.asarray(self.target) * (1 + self.axial) - np.asarray(self.source)
        return (np.asarray(pixels) * rho[..., None] + fraction * delta) / denom[..., None]

    def path(self):
        return [
            dict(
                t=t,
                xy=self.project(self.source, fraction=t).tolist(),
                scale=1 / (1 + t * self.axial),
            )
            for t in (0, 0.25, 0.5, 0.75, 1)
        ]


@dataclass(frozen=True)
class Plane:
    start: float
    end: float
    agreement: float


def fit_strip(depth, mask, p, q, side, offset=0.0):
    """Estimate 1/Z=a*x+b*y+c on one side of the segment, excluding the object."""
    h, w = depth.shape
    radius = max(4, round(0.045 * min(h, w)))
    # Disjoint columns at each of 17 positions, with a central gap around the cursor.
    dx, dy = np.meshgrid(
        side * (offset + np.linspace(0.45, 1.55, 6)) * radius, np.linspace(0.15, 1.35, 5) * radius
    )
    xy = np.linspace(p, q, 17)[:, None, :] + np.column_stack((dx.ravel(), dy.ravel()))
    x, y = np.rint(xy).astype(int).reshape(-1, 2).T
    t = np.repeat(np.linspace(0, 1, 17), dx.size)
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    x, y, t = x[valid], y[valid], t[valid]
    z = depth[y, x]
    keep = (mask[y, x] == 0) & (z > 0) & np.isfinite(z)
    if keep.sum() < 40:
        return None
    x, y, t, z = x[keep], y[keep], t[keep], z[keep].astype(float)
    design = np.column_stack(((x - p[0]) / radius, (y - p[1]) / radius, np.ones_like(z)))
    # Relative inverse-depth residuals. Cauchy weights suppress occluding surfaces.
    a = design * z[:, None]
    weights = np.ones(len(z))
    for _ in range(6):
        coef, _, rank, _ = np.linalg.lstsq(a * weights[:, None], weights, rcond=None)
        if rank != 3:
            return None
        residual = np.abs(a @ coef - 1)
        weights = 1 / np.sqrt(1 + (residual / 0.04) ** 2)
    inv0 = coef[2]
    inv1 = coef @ [(q[0] - p[0]) / radius, (q[1] - p[1]) / radius, 1.0]
    if min(inv0, inv1) <= 0:
        return None
    # A good fit concentrated near one endpoint is insufficient.
    bins = np.minimum((t * 3).astype(int), 2)
    counts = np.bincount(bins, minlength=3)
    if counts.min() < 12:
        return None
    score = np.min(np.bincount(bins, weights=residual < 0.08, minlength=3) / counts)
    return Plane(float(1 / inv0), float(1 / inv1), float(score))


@dataclass(frozen=True)
class Evidence:
    local: Motion
    left: Plane | None
    right: Plane | None

    def plane(self):
        if not self.left or not self.right:
            return None
        left, right = self.left, self.right
        return Motion(
            self.local.source,
            self.local.target,
            math.sqrt(left.start * right.start),
            math.sqrt(left.end * right.end),
            "paired plane",
        )

    def reliable(self):
        if not self.left or not self.right:
            return False
        left, right = self.left, self.right
        return (
            min(left.agreement, right.agreement) >= 0.70
            and max(
                left.start / right.start,
                right.start / left.start,
                left.end / right.end,
                right.end / left.end,
            )
            <= 1.12
        )

    def resolve(self):
        return self.plane() if self.reliable() else self.local


def estimate(depth, mask, target):
    p = anchor(mask)
    q = tuple(target)
    h, w = depth.shape
    if mask.shape != depth.shape or not (0 <= q[0] < w and 0 <= q[1] < h):
        raise ValueError("Mask and target must lie in the depth frame")
    c = measure(depth, p, q)
    local = Motion(p, q, c.source_z, c.target_z, "local fallback")
    if p == q:
        return Evidence(Motion(p, q, c.source_z, c.source_z, "identity"), None, None)
    return Evidence(local, fit_strip(depth, mask, p, q, -1), fit_strip(depth, mask, p, q, 1))


@dataclass(frozen=True)
class Solution:
    motion: Motion
    visibility_z: float
    backed: bool

    def diagnostic(self, intrinsics=None):
        m = self.motion
        payload = dict(
            axialFraction=m.axial,
            path=m.path(),
            surfaceAgreement=self.backed,
            visibilityDepth=self.visibility_z,
        )
        if intrinsics is not None:
            payload["cameraTranslation"] = m.vector(intrinsics).tolist()
        return payload


def solve(evidence, height, coefficients):
    """Use the paired surface only when nearer content plausibly hides the target.

    Preserve the old visibility threshold when the calibrated predictor is used.
    """
    m = evidence.local
    supported = evidence.reliable()
    if m.source == m.target:
        return Solution(m, m.target_z, False)
    if supported:
        plane = evidence.plane()
        # Confirm that both strips transport the actual source support.
        source_match = abs(math.log(plane.source_z / m.source_z)) <= math.log(1.12)
        if source_match and plane.target_z > 1.25 * m.target_z:
            return Solution(
                Motion(
                    m.source,
                    m.target,
                    plane.source_z,
                    plane.target_z,
                    "Surface behind nearer depth",
                ),
                plane.target_z,
                True,
            )
    a, b = coefficients
    log_scale = a * math.log(m.scale) + b * (m.target[1] - m.source[1]) / height
    effective = m.source_z / math.exp(log_scale)
    return Solution(
        Motion(m.source, m.target, m.source_z, effective, "Calibrated trajectory"),
        m.target_z,
        supported,
    )


def conditioned(base, shape, spread):
    """Median of log-scale conditional on an explicit move toward the camera."""
    from statistics import NormalDist

    m = base.motion
    distance = math.dist(m.source, m.target) / math.hypot(*shape)
    if not distance:
        return base
    if spread <= 0 or not math.isfinite(spread):
        raise ValueError("Invalid log-scale spread")
    sigma = spread * math.sqrt(distance)
    mu = math.log(m.scale)
    # Solve Phi(-z) = Phi(mu/sigma)/2 for z with the survival function.
    tail = 0.25 * math.erfc(-mu / (math.sqrt(2) * sigma))
    if tail == 0:
        positive = math.log(2) * sigma**2 / (-mu)
    else:
        positive = max(0.0, mu - sigma * NormalDist().inv_cdf(tail))
    corrected = Motion(
        m.source, m.target, m.source_z, m.source_z / math.exp(positive), "Toward camera · " + m.mode
    )
    return Solution(corrected, base.visibility_z, base.backed)


def continue_surface(depth, mask, evidence):
    """Explicit intent to remain on the same support. Retry outside a central obstruction."""
    m = evidence.local
    if m.source == m.target:
        return Solution(m, m.target_z, False)
    for offset in (0.0, 1.5):
        candidate = (
            evidence
            if not offset
            else Evidence(
                m, *[fit_strip(depth, mask, m.source, m.target, side, offset) for side in (-1, 1)]
            )
        )
        if candidate.reliable():
            plane = candidate.plane()
            if abs(math.log(plane.source_z / m.source_z)) <= math.log(1.12):
                label = "Outer strips" if offset else "Inner strips"
                return Solution(
                    Motion(m.source, m.target, plane.source_z, plane.target_z, label),
                    plane.target_z,
                    True,
                )
    return Solution(m, m.target_z, False)
