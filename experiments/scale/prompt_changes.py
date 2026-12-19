"""Compare calibrated point and 10% padded-box widths within reference-size strata."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def compare(results):
    with (results / "prompt_moves.csv").open() as stream:
        rows = {
            (r["case"], r["prompt"]): r for r in csv.DictReader(stream) if r["rule"] == "combined"
        }
    groups = defaultdict(list)
    for (case, prompt), point in rows.items():
        if prompt != "point":
            continue
        ratio = int(point["target_width"]) / int(point["true_width"])
        change = "growth" if ratio > 1.1 else "shrink" if ratio < 0.9 else "stable"
        box = rows[case, "box10"]
        for key in ("all", change):
            groups[key].append((point["pair"], float(point["ape"]), float(box["ape"])))
    rng = np.random.default_rng(2026)
    output = []
    for key, values in groups.items():
        pairs, first, second = zip(*values)
        diff = np.asarray(second) - np.asarray(first)
        indices = np.unique(pairs, return_inverse=True)[1]
        counts = np.bincount(indices)
        sums = np.bincount(indices, weights=diff)
        draws = rng.integers(0, len(counts), (10000, len(counts)))
        lo, hi = np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975])
        if key == "all":
            # Use the original bootstrap draws for the comparison reported in both tables.
            with (results / "prompt_contrasts.csv").open() as stream:
                common = next(
                    r
                    for r in csv.DictReader(stream)
                    if r["comparison"] == "box10 minus point" and r["metric"] == "ape"
                )
                lo, hi = float(common["lo"]), float(common["hi"])
        output.append(
            dict(
                change=key,
                n=len(values),
                point=np.mean(first),
                box10=np.mean(second),
                delta=np.mean(diff),
                lo=lo,
                hi=hi,
                better=(diff < 0).sum(),
                tied=(diff == 0).sum(),
                worse=(diff > 0).sum(),
            )
        )
    with (results / "prompt_changes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    compare(parser.parse_args().results)
