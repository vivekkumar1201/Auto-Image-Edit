"""Pair-grouped cross-validation. Fit from annotation widths only on training pairs."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from prepare import annotation, names

from placement import placement_geometry
from relocate import render_move
from scale_model import anchor, measure


def fold(name):
    return (int(name.split("_")[0][1:]) - 1) % 5


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_case(data, cache, name, visible_only):
    pair, direction = name.split("_")
    other = f"{pair}_{3 - int(direction)}"
    with np.load(cache / (name + ".npz")) as features:
        depth = features["depth"]
        truth = annotation(data, other, depth.shape[::-1])
        full_path = data / (other + "_amodal.png")
        extent = truth
        if full_path.exists() and not visible_only:
            full = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)
            extent = cv2.resize(
                (full > 127).astype("uint8") * 255,
                depth.shape[::-1],
                interpolation=cv2.INTER_NEAREST,
            )
        return depth, features["annotation"], features["sam"], truth, extent, full_path.exists()


def width(mask):
    return cv2.boundingRect(mask)[2]


def fit(data, cache, cases, visible_only):
    features, labels = [], []
    for name in cases:
        depth, mask, _, _, truth, _ = read_case(data, cache, name, visible_only)
        cues = measure(depth, anchor(mask), anchor(truth))
        features.append(cues.features)
        labels.append(math.log(width(truth) / width(mask)))
    x, y = np.array(features), np.array(labels)
    models = {}
    for held_out in [0, 1, 2, 3, 4, "all_data_fit"]:
        train = np.array([fold(name) != held_out for name in cases])
        weights = {}
        for model, columns in [("depth_fit", [0]), ("vertical_fit", [1]), ("combined", [0, 1])]:
            coefficients = np.zeros(2)
            coefficients[columns] = np.linalg.lstsq(x[train][:, columns], y[train], rcond=None)[0]
            weights[model] = coefficients.tolist()
        models[str(held_out)] = weights
    return models


def predictions(depth, mask, target, weights):
    source = anchor(mask)
    cues = measure(depth, source, target)
    cursor_z = float(depth[target[1], target[0]])
    yield "fixed", 1.0, cursor_z
    try:
        zs = placement_geometry(depth, mask, source)[1]
        raw_scale = zs / cursor_z
    except ValueError:
        raw_scale = None
    yield "cursor", raw_scale, cursor_z
    yield "cursor_or_fixed", raw_scale if raw_scale is not None else 1.0, cursor_z
    try:
        _, zs, zt, _ = placement_geometry(depth, mask, target)
        yield "support", zs / zt, zt
    except ValueError:
        yield "support", None, None
    yield "symmetric", cues.source_z / cues.target_z, cues.target_z
    for model, coefficients in weights.items():
        yield model, cues.scale(coefficients), cues.target_z


def distance_iou(predicted, truth):
    """Distance-IoU of visible, half-open boxes, using native [-1, 1] units."""
    if not predicted.any():
        return -1.0
    x, y, w, h = cv2.boundingRect(predicted)
    u, v, a, b = cv2.boundingRect(truth)
    intersection = max(0, min(x + w, u + a) - max(x, u)) * max(0, min(y + h, v + b) - max(y, v))
    union = w * h + a * b - intersection
    center_sq = (x + w / 2 - u - a / 2) ** 2 + (y + h / 2 - v - b / 2) ** 2
    diagonal_sq = (max(x + w, u + a) - min(x, u)) ** 2 + (max(y + h, v + b) - min(y, v)) ** 2
    return intersection / union - center_sq / diagonal_sq


def score(data, cache, cases, models, visible_only):
    rows = []
    for name in cases:
        depth, annotated, sam, visible_truth, truth, extra = read_case(
            data, cache, name, visible_only
        )
        target = anchor(truth)
        # RGB and the restored plate do not enter the renderer's alpha/visibility path.
        blank = np.zeros((*depth.shape, 3), dtype=np.uint8)
        for mode, mask in [("annotation", annotated), ("sam", sam)]:
            weights = models[str(fold(name))]
            for method, scale, zt in predictions(depth, mask, target, weights):
                row = dict(
                    case=name,
                    pair=name.split("_")[0],
                    fold=fold(name),
                    mask=mode,
                    method=method,
                    amodal_available=extra,
                    source_width=width(mask),
                    true_source_width=width(annotated),
                    target_width=width(truth),
                    scale=scale,
                    ape=None,
                    abs_log=None,
                    iou=None,
                    diou=None,
                    contact=None,
                    hit=0,
                )
                if scale is not None:
                    _, _, _, alpha, _ = render_move(
                        blank,
                        mask,
                        target,
                        depth=depth,
                        background=blank,
                        contact_depths=(zt, zt),
                        scale_override=scale,
                    )
                    visible = (alpha > 0.5).astype(np.uint8)
                    overlap = (
                        np.logical_and(visible, visible_truth).sum()
                        / np.logical_or(visible, visible_truth).sum()
                    )
                    ratio = width(mask) * scale / width(truth)
                    row.update(
                        ape=100 * abs(ratio - 1),
                        abs_log=abs(math.log(ratio)),
                        iou=overlap,
                        diou=distance_iou(visible, visible_truth),
                        hit=int(abs(ratio - 1) <= 0.10 + 1e-10),
                    )
                    if visible.any():
                        row["contact"] = np.linalg.norm(np.subtract(anchor(visible), target))
                rows.append(row)
    return rows


def summarize(rows):
    result = []
    for mode, method in dict.fromkeys((r["mask"], r["method"]) for r in rows):
        group = [r for r in rows if r["mask"] == mode and r["method"] == method]
        valid = [r for r in group if r["scale"] is not None]
        errors = [r["ape"] for r in valid]
        result.append(
            dict(
                mask=mode,
                method=method,
                completed=len(valid),
                mean_ape=np.mean(errors),
                median_ape=np.median(errors),
                hits=sum(r["hit"] for r in group),
                mean_abs_log=np.mean([r["abs_log"] for r in valid]),
                mean_iou=np.mean([r["iou"] for r in valid]),
                mean_diou=np.mean([r["diou"] for r in valid]),
                mean_contact=np.mean([r["contact"] for r in valid if r["contact"] is not None]),
                empty=sum(r["contact"] is None for r in valid),
            )
        )
    return result


def contrasts(rows):
    # Resample whole pairs. These intervals condition on the saved out-of-fold predictions.
    rng = np.random.default_rng(2026)
    output = []
    for mode in ("annotation", "sam"):
        combined = {r["case"]: r for r in rows if r["mask"] == mode and r["method"] == "combined"}
        for method in (
            "fixed",
            "cursor",
            "cursor_or_fixed",
            "support",
            "symmetric",
            "vertical_fit",
            "depth_fit",
        ):
            matched = [
                r
                for r in rows
                if r["mask"] == mode and r["method"] == method and r["scale"] is not None
            ]
            indices = np.unique([r["pair"] for r in matched], return_inverse=True)[1]
            counts = np.bincount(indices)
            draws = rng.integers(0, len(counts), (10000, len(counts)))
            for metric in ("ape", "abs_log", "iou"):
                base = np.array([r[metric] for r in matched])
                ours = np.array([combined[r["case"]][metric] for r in matched])
                sums = np.bincount(indices, weights=ours - base)
                bootstrap = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
                lo, hi = np.quantile(bootstrap, [0.025, 0.975])
                output.append(
                    dict(
                        mask=mode,
                        baseline=method,
                        metric=metric,
                        n=len(base),
                        baseline_mean=base.mean(),
                        combined_mean=ours.mean(),
                        delta=(ours - base).mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "cache", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--visible-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cases = names(args.data)
    assert Counter(map(fold, cases)).keys() == set(range(5))
    assert len(cases) == 162 and len({n.split("_")[0] for n in cases}) == 100
    models = fit(args.data, args.cache, cases, args.visible_only)
    results = score(args.data, args.cache, cases, models, args.visible_only)
    assert len(results) == 2 * 8 * len(cases)
    (args.out / "weights.json").write_text(json.dumps(models, indent=2) + "\n")
    write(args.out / "moves.csv", results)
    write(args.out / "summary.csv", summarize(results))
    write(args.out / "contrasts.csv", contrasts(results))
