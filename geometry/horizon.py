"""Ground-plane vanishing line from single-image calibration (Cor. 1 of docs/v2/FORMULATION.md).

Convention follows GeoCalib (geocalib/gravity.py, Gravity.from_rp): camera frame x right, y down, z forward,
and its "gravity" vector  g(r, p) = (-sin r cos p, -cos r cos p, sin p)  equals (0, -1, 0) for a level camera,
i.e. it points *up* in this frame. The ground plane normal is parallel to g, so by Prop. 1

    lam ∝ K^-T (-g)

which is positive below the horizon. The metric factor (camera height) cancels in the scale ratio.
"""
from __future__ import annotations

import numpy as np


def up_vector(roll, pitch):
    sr, cr, sp, cp = np.sin(roll), np.cos(roll), np.sin(pitch), np.cos(pitch)
    return np.array([-sr * cp, -cr * cp, sp])


def intrinsics(f, width, height):
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def ground_line(roll, pitch, f, width, height):
    return np.linalg.inv(intrinsics(f, width, height)).T @ (-up_vector(roll, pitch))


def ground_line_with_cov(roll, pitch, f, width, height, sd_roll, sd_pitch, sd_f):
    """Line and covariance from independent standard deviations of roll, pitch (rad) and focal (px).

    GeoCalib's joint covariance is expressed in its optimiser's tangent parameters, so we use its reported
    per-parameter uncertainties and assume independence (an approximation, stated in the formulation).
    """
    x0 = np.array([roll, pitch, f])
    fn = lambda x: ground_line(x[0], x[1], x[2], width, height)
    steps = np.array([1e-6, 1e-6, 1e-3 * f])
    jac = np.column_stack([(fn(x0 + e) - fn(x0 - e)) / (2 * e[i]) for i, e in enumerate(np.diag(steps))])
    cov = np.diag([sd_roll ** 2, sd_pitch ** 2, sd_f ** 2])
    return fn(x0), jac @ cov @ jac.T


def geocalib_line(image_rgb, model=None, device="cpu"):
    """Run GeoCalib (Veicht et al., ECCV 2024) on an RGB uint8 image; return (lam, cov, info).

    Requires torch and the geocalib package; weights are fetched by GeoCalib from its GitHub release.
    """
    import torch
    from geocalib import GeoCalib

    model = model or GeoCalib(weights="pinhole").to(device)
    h, w = image_rgb.shape[:2]
    img = (torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1).float() / 255.0).to(device)
    with torch.inference_mode():
        out = model.calibrate(img)
    roll, pitch = [float(v) for v in out["gravity"].rp.reshape(-1)[:2].cpu()]
    f = float(out["camera"].f.reshape(-1)[0].cpu())
    sd = [float(out[k].reshape(-1)[0].cpu()) for k in ("roll_uncertainty", "pitch_uncertainty", "focal_uncertainty")]
    lam, cov = ground_line_with_cov(roll, pitch, f, w, h, *sd)
    return lam, cov, dict(roll=roll, pitch=pitch, f=f, sd_roll=sd[0], sd_pitch=sd[1], sd_f=sd[2])
