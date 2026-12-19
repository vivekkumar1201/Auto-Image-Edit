"""Fixed-endpoint measurements on ReS and independent analytic translation checks."""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scale"))
from evaluate import fold, predictions, read_case, width, write
from prepare import names

from relocate import render_move
from scale_model import anchor
from translation import Motion, Solution, estimate, solve, conditioned, continue_surface

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/scale/results"


def controls(e, h, coefs, baseline):
    m = e.local

    def from_scale(scale, method, visibility):
        return Motion(m.source, m.target, m.source_z, m.source_z / scale, method), visibility

    for key in ("fixed", "cursor_or_fixed", "combined", "depth_fit"):
        s, z = baseline[key]
        yield key, *from_scale(s, key, z)
    yield "patch", m, m.target_z
    a = e.resolve()
    yield "plane", a, a.target_z
    fitted = solve(e, h, coefs)
    yield "selective", fitted.motion, fitted.visibility_z


def center(mask):
    moments = cv2.moments(mask, binaryImage=True)
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def trial(depth, mask, q, weights):
    e = estimate(depth, mask, q)
    preds = {k: (s, z) for k, s, z in predictions(depth, mask, q, weights)}
    return e, controls(e, depth.shape[0], weights["combined"], preds)


def photos(args):
    weights = json.loads((RESULTS / "weights.json").read_text())
    rows = []
    for name in names(args.data):
        depth, ann, sam, visible, extent, _ = read_case(args.data, args.cache, name, False)
        q = anchor(extent)
        ratio = width(extent) / width(ann)
        group = "grow" if ratio > 1.1 else "shrink" if ratio < 0.9 else "stable"
        masks = {"annotated": ann, "point": sam}
        if args.prompts:
            with np.load(args.prompts / (name + ".npz")) as prompt:
                masks["box10"] = prompt["box10"]
        for selection, mask in masks.items():
            blank = np.zeros((*mask.shape, 3), np.uint8)
            e, methods = trial(depth, mask, q, weights[str(fold(name))])
            surface = continue_surface(depth, mask, e)
            for key, m, z in [*methods, ("same_surface", surface.motion, surface.visibility_z)]:
                alpha = render_move(
                    blank,
                    mask,
                    q,
                    depth=depth,
                    background=blank,
                    contact_depths=(m.source_z, z),
                    scale_override=m.scale,
                )[3]
                out = (alpha > 0.5).astype("uint8")
                iou = np.logical_and(out, visible).sum() / np.logical_or(out, visible).sum()
                # The silhouette centroid is not supplied to the estimator.
                err = np.linalg.norm(center(out) - center(visible)) if out.any() else None
                wp = m.scale * width(mask) / width(extent)
                rows.append(
                    dict(
                        case=name,
                        pair=name.split("_")[0],
                        selection=selection,
                        group=group,
                        method=key,
                        plane_ok=int(e.reliable()),
                        mode=m.mode,
                        scale=m.scale,
                        axial=m.axial,
                        ape=100 * abs(wp - 1),
                        abs_log=abs(math.log(wp)),
                        hit=int(abs(wp - 1) <= 0.1 + 1e-10),
                        iou=iou,
                        centroid_px=err,
                        grows=int(m.scale > 1.0000001),
                    )
                )
    write(args.out / "photos.csv", rows)
    stats = []
    for select in masks:
        for group in ("all", "grow", "stable", "shrink"):
            for method in dict.fromkeys(r["method"] for r in rows):
                g = [
                    r
                    for r in rows
                    if r["selection"] == select
                    and r["method"] == method
                    and (group == "all" or r["group"] == group)
                ]
                stats.append(
                    dict(
                        selection=select,
                        group=group,
                        method=method,
                        n=len(g),
                        plane_ok=sum(r["plane_ok"] for r in g),
                        overrides=sum(r["mode"] == "Surface behind nearer depth" for r in g),
                        hits=sum(r["hit"] for r in g),
                        grows=sum(r["grows"] for r in g),
                        empty=sum(r["centroid_px"] is None for r in g),
                        **{
                            k: np.mean([r[k] for r in g if r[k] is not None])
                            for k in ("ape", "abs_log", "iou", "centroid_px")
                        },
                    )
                )
    write(args.out / "photos_summary.csv", stats)
    return rows


def scenes(seed, n, holdout=False):
    rng = np.random.default_rng(seed)
    h, w = 240, 320
    y, x = np.mgrid[:h, :w]
    for i in range(n):
        f = rng.uniform(240, 380)
        k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        # Ground plane in camera coordinates: Y + tilt * X + pitch * Z = height.
        height = rng.uniform(1.2, 1.8)
        tilt = rng.uniform(-0.075, 0.075)
        pitch = rng.uniform(0.12, 0.22)
        p = (int(rng.integers(54, 266)), int(rng.integers(108, 141)))
        q = (int(rng.integers(54, 266)), int(rng.integers(176, 221)))

        def xyz(point):
            ray = np.linalg.solve(k, [*point, 1.0])
            return height * ray / (np.array([tilt, 1.0, pitch]) @ ray)

        start, end = xyz(p), xyz(q)
        ideal = height / np.maximum((y - h / 2 + tilt * (x - w / 2)) / f + pitch, 0.01)
        mask = np.zeros((h, w), np.uint8)
        cv2.circle(mask, (p[0], p[1] - 12), 12, 255, -1)
        ideal[mask > 0] = start[2]
        noisy = ideal * np.exp(rng.normal(0, 0.015, (h, w)))
        half = int(rng.integers(3, 26 if holdout else 16))
        obstacle = (abs(x - q[0]) <= half) & (y >= q[1] - 32) & (y <= q[1] + 5)
        changed = noisy.copy()
        changed[obstacle] = end[2] * rng.uniform(0.45, 0.75)
        # The same observed foreground may itself be the intended support.
        front = xyz(q) * (changed[q[1], q[0]] / end[2])
        step = noisy.copy()
        step[y >= (p[1] + q[1]) // 2] *= 0.72
        for kind, d, goal in [
            ("ideal", ideal, end),
            ("noise", noisy, end),
            ("hidden", changed, end),
            ("front", changed, front),
            ("step", step, 0.72 * end),
        ]:
            yield i, kind, k, p, q, start, goal, mask, d.astype(np.float32), half


def synthetic(args, holdout=False):
    weights = json.loads((RESULTS / "weights.json").read_text())["all_data_fit"]
    fit = json.loads((args.out / "foreground_fits.json").read_text())["all_data_fit"]
    rows = []
    for i, kind, k, p, q, start, goal, mask, depth, half in scenes(
        args.seed + int(holdout), args.count, holdout
    ):
        e, methods = trial(depth, mask, q, weights)
        actual = goal - start
        assert actual[2] < 0
        options = list(methods)
        options.append(("same_surface", continue_surface(depth, mask, e).motion, None))
        base = solve(e, depth.shape[0], weights["combined"])
        options.append(("conditioned", conditioned(base, depth.shape, fit["spread"]).motion, None))
        options.append(
            (
                "median_growth",
                Motion(p, q, e.local.source_z, e.local.source_z / fit["constant"], "median"),
                None,
            )
        )
        # Single-pixel depth control with no averaging at either end.
        options.append(
            (
                "pixel",
                Motion(p, q, float(depth[p[1], p[0]]), float(depth[q[1], q[0]]), "pixel"),
                None,
            )
        )
        for key, m, _ in options:
            delta = m.vector(k)
            # Independent projection of the physical midpoint for constant-speed travel.
            mid = k @ ((start + goal) / 2)
            error = np.linalg.norm(m.project(p, fraction=0.5) - mid[:2] / mid[2])
            rows.append(
                dict(
                    case=i,
                    scene=kind,
                    method=key,
                    half_width=half,
                    mode=m.mode,
                    midpoint_px=error,
                    dx=delta[0],
                    dy=delta[1],
                    dz=delta[2],
                    true_dx=actual[0],
                    true_dy=actual[1],
                    true_dz=actual[2],
                    vector_m=np.linalg.norm(delta - actual),
                    axial_m=abs(delta[2] - actual[2]),
                    ape=100 * abs(m.scale * goal[2] / start[2] - 1),
                    override=int(m.mode.endswith("Surface behind nearer depth")),
                )
            )
    prefix = "stress" if holdout else "synthetic"
    write(args.out / (prefix + ".csv"), rows)
    stats = []
    for kind, key in dict.fromkeys((r["scene"], r["method"]) for r in rows):
        g = [r for r in rows if r["scene"] == kind and r["method"] == key]
        stats.append(
            dict(
                scene=kind,
                method=key,
                n=len(g),
                overrides=sum(r["override"] for r in g),
                **{
                    k: np.mean([r[k] for r in g])
                    for k in ("vector_m", "axial_m", "ape", "midpoint_px")
                },
            )
        )
    write(args.out / (prefix + "_summary.csv"), stats)
    return rows


def train(data, cache, models):
    rows = []
    for name in names(data):
        d, m, _, _, goal, _ = read_case(data, cache, name, False)
        p, q = anchor(m), anchor(goal)
        dist = math.dist(p, q) / math.hypot(*d.shape)
        e, _ = trial(d, m, q, models["all_data_fit"])
        rows.append(
            (
                fold(name),
                math.log(e.local.scale),
                (q[1] - p[1]) / d.shape[0],
                math.log(width(goal) / width(m)),
                dist,
            )
        )
    fits = {}
    for key in models:
        a, b = models[key]["combined"]
        train = [r for r in rows if str(r[0]) != key]
        errors = [abs(y - a * x - b * h) / math.sqrt(dist) for _, x, h, y, dist in train if dist]
        fits[key] = dict(
            spread=float(np.median(errors) / 0.67448975),
            constant=float(np.median([math.exp(y) for _, _, _, y, _ in train if y > 0])),
        )
    return fits


def foreground(args):
    models = json.loads((RESULTS / "weights.json").read_text())
    fits = train(args.data, args.cache, models)
    (args.out / "foreground_fits.json").write_text(json.dumps(fits, indent=2) + "\n")
    results = []
    for name in names(args.data):
        d, ann, sam, vis, goal, _ = read_case(args.data, args.cache, name, False)
        q = anchor(goal)
        key = str(fold(name))
        weights = models[key]
        fit = fits[key]
        masks = {"annotated": ann, "point": sam}
        if args.prompts:
            with np.load(args.prompts / (name + ".npz")) as z:
                masks["box10"] = z["box10"]
        for selection, mask in masks.items():
            e, options = trial(d, mask, q, weights)
            values = {k: m.scale for k, m, _ in options}
            raw = solve(e, d.shape[0], weights["combined"])
            decision = conditioned(raw, d.shape, fit["spread"])
            methods = {
                "fixed": 1.0,
                "calibrated": values["combined"],
                "median_growth": fit["constant"],
                "clamp_patch": max(1, e.local.scale),
                "clamp_calibrated": max(1, values["combined"]),
                "clamp_cursor": max(1, values["cursor_or_fixed"]),
                "conditioned_no_plane": conditioned(
                    Solution(
                        Motion(
                            e.local.source,
                            q,
                            e.local.source_z,
                            e.local.source_z / values["combined"],
                            "calibrated",
                        ),
                        raw.visibility_z,
                        False,
                    ),
                    d.shape,
                    fit["spread"],
                ).motion.scale,
                "conditioned": decision.motion.scale,
            }
            for method, s in methods.items():
                ratio = width(mask) * s / width(goal)
                results.append(
                    dict(
                        case=name,
                        pair=name.split("_")[0],
                        fold=fold(name),
                        selection=selection,
                        width_ratio=width(goal) / width(ann),
                        method=method,
                        scale=s,
                        axial=1 / s - 1,
                        ape=100 * abs(ratio - 1),
                        abs_log=abs(math.log(ratio)),
                        hit=int(abs(ratio - 1) <= 0.1 + 1e-10),
                    )
                )
    write(args.out / "foreground.csv", results)
    stats, intervals = [], []
    rng = np.random.default_rng(202601)
    for selection in masks:
        for group in ("greater", "grow", "wrong_direction"):
            table = {}
            for method in methods:
                g = [
                    r
                    for r in results
                    if r["method"] == method
                    and r["selection"] == selection
                    and (
                        r["width_ratio"] > 1.1
                        if group == "grow"
                        else r["width_ratio"] > 1
                        if group == "greater"
                        else r["width_ratio"] < 0.9
                    )
                ]
                table[method] = np.array([r["ape"] for r in g])
                stats.append(
                    dict(
                        selection=selection,
                        group=group,
                        method=method,
                        n=len(g),
                        mean_ape=table[method].mean(),
                        median_ape=np.median(table[method]),
                        hits=sum(r["hit"] for r in g),
                        abs_log=np.mean([r["abs_log"] for r in g]),
                    )
                )
            ids = np.unique([r["pair"] for r in g], return_inverse=True)[1]
            counts = np.bincount(ids)
            draws = rng.integers(0, len(counts), (10000, len(counts)))
            for method, ref in table.items():
                if method == "conditioned":
                    continue
                diff = table["conditioned"] - ref
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(
                    sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]
                )
                intervals.append(
                    dict(
                        selection=selection,
                        group=group,
                        baseline=method,
                        delta=diff.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    write(args.out / "foreground_summary.csv", stats)
    write(args.out / "foreground_contrasts.csv", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cache", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--seed", type=int, default=202601)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    photos(args)
    foreground(args)
    synthetic(args)
    synthetic(args, holdout=True)
