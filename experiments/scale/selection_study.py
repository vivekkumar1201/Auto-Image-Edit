"""Compare a simulated point, padded boxes and optional correction at one fixed destination."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from evaluate import fold, predictions, read_case, width, write
from prepare import names

from relocate import render_move
from scale_model import anchor
from selection_review import suggest_box
from studio_models import removal_mask


def iou(a, b):
    return np.logical_and(a, b).sum() / np.logical_or(a, b).sum()


def measure_case(name, depth, start, visible, extent, mask, prompt, score, weights):
    target = anchor(extent)
    blank = np.zeros((*mask.shape, 3), np.uint8)
    hole = removal_mask(mask) > 0
    for rule, scale, zt in predictions(depth, mask, target, weights):
        if rule not in ("fixed", "cursor_or_fixed", "depth_fit", "combined"):
            continue
        alpha = render_move(
            blank,
            mask,
            target,
            depth=depth,
            background=blank,
            contact_depths=(zt, zt),
            scale_override=scale,
        )[3]
        ratio = width(mask) * scale / width(extent)
        untouched = np.count_nonzero((start > 0) & ~hole & (alpha == 0)) / np.count_nonzero(start)
        yield dict(
            case=name,
            pair=name.split("_")[0],
            fold=fold(name),
            prompt=prompt,
            rule=rule,
            point_score=score,
            review=int(suggest_box(score)),
            source_iou=iou(mask, start),
            source_width=width(mask),
            true_width=width(start),
            width_miss=int(abs(width(mask) / width(start) - 1) > 0.25),
            target_width=width(extent),
            scale=scale,
            ape=100 * abs(ratio - 1),
            hit=int(abs(ratio - 1) <= 0.1 + 1e-10),
            iou=iou(alpha > 0.5, visible),
            untouched=untouched,
            remnant=int(untouched > 0.10),
        )


def contrast(point, other, label, rng):
    indices = np.unique([r["pair"] for r in point], return_inverse=True)[1]
    counts = np.bincount(indices)
    draws = rng.integers(0, len(counts), (10000, len(counts)))
    for metric in ("ape", "iou", "remnant"):
        delta = np.array([b[metric] - a[metric] for a, b in zip(point, other, strict=True)])
        sums = np.bincount(indices, weights=delta)
        lo, hi = np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975])
        yield dict(comparison=label, metric=metric, delta=delta.mean(), lo=lo, hi=hi)


def evaluate(data, cache, prompts, results):
    models = json.loads((results / "weights.json").read_text())
    rows = []
    for name in names(data):
        depth, start, sam, visible, extent, _ = read_case(data, cache, name, False)
        with np.load(prompts / (name + ".npz")) as saved:
            score = float(saved["point_score"])
            for prompt in ("point", "box0", "box10", "box25"):
                mask = sam if prompt == "point" else saved[prompt]
                rows.extend(
                    measure_case(
                        name,
                        depth,
                        start,
                        visible,
                        extent,
                        mask,
                        prompt,
                        score,
                        models[str(fold(name))],
                    )
                )
    with (results / "moves.csv").open() as f:
        old = {(r["case"], r["method"]): r for r in csv.DictReader(f) if r["mask"] == "sam"}
    for r in rows:
        if r["prompt"] == "point":
            assert all(float(old[r["case"], r["rule"]][k]) == r[k] for k in ("scale", "ape", "iou"))
    # Exploratory follow-up after noticing that the absolute 0.80 cutoff rarely fires.
    # Each held-out pair uses only the point-score distribution in OTHER folds.
    point_rows = [r for r in rows if r["prompt"] == "point" and r["rule"] == "combined"]
    cutoffs = {
        f: np.quantile([r["point_score"] for r in point_rows if r["fold"] != f], 0.25)
        for f in range(5)
    }
    for row in rows:
        row["q25"] = cutoffs[row["fold"]]
        row["review25"] = int(row["point_score"] < row["q25"])
    write(results / "prompt_moves.csv", rows)
    summary = []
    contrasts = []
    rng = np.random.default_rng(2026)
    for rule in ("combined", "fixed", "cursor_or_fixed", "depth_fit"):
        groups = {
            p: [r for r in rows if r["rule"] == rule and r["prompt"] == p]
            for p in ("point", "box0", "box10", "box25")
        }
        point, box = groups["point"], groups["box10"]
        assert [r["case"] for r in point] == [r["case"] for r in box]
        groups["review"] = [b if p["review"] else p for p, b in zip(point, box, strict=True)]
        groups["review25"] = [b if p["review25"] else p for p, b in zip(point, box, strict=True)]
        for prompt, g in groups.items():
            n_box = sum(r["prompt"] != "point" for r in g)
            summary.append(
                dict(
                    prompt=prompt,
                    rule=rule,
                    n=len(g),
                    boxes=n_box,
                    mean_ape=np.mean([r["ape"] for r in g]),
                    median_ape=np.median([r["ape"] for r in g]),
                    hits=sum(r["hit"] for r in g),
                    source_iou=np.mean([r["source_iou"] for r in g]),
                    width_misses=sum(r["width_miss"] for r in g),
                    iou=np.mean([r["iou"] for r in g]),
                    remnants=sum(r["remnant"] for r in g),
                )
            )
            if rule == "combined" and prompt != "point":
                contrasts.extend(contrast(point, g, prompt + " minus point", rng))
        if rule == "combined":
            # Expected benefit when the same number of cases are selected uniformly at random.
            review = groups["review25"]
            freq = np.mean([r["review25"] for r in point])
            random_policy = [
                {k: a[k] + freq * (b[k] - a[k]) for k in ("ape", "iou", "remnant")}
                for a, b in zip(point, box, strict=True)
            ]
            for r, p in zip(random_policy, point, strict=True):
                r["pair"] = p["pair"]
            contrasts.extend(
                contrast(random_policy, review, "review25 minus random expectation", rng)
            )
    write(results / "prompt_summary.csv", summary)
    write(results / "prompt_contrasts.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cache", "prompts", "results"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    evaluate(args.data, args.cache, args.prompts, args.results)
