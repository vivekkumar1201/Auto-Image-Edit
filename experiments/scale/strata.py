"""Post hoc diagnostic partitions, never used for model selection or inference."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate import write

out = Path(sys.argv[1])
with (out / "moves.csv").open() as handle:
    rows = list(csv.DictReader(handle))
bins = defaultdict(list)
for r in rows:
    if r["method"] not in ("fixed", "combined", "depth_fit"):
        continue
    ratio = float(r["target_width"]) / float(r["true_source_width"])
    discrepancy = abs(float(r["source_width"]) / float(r["true_source_width"]) - 1)
    bins[r["mask"], r["method"], "amodal_" + r["amodal_available"]].append(r)
    change = "growth" if ratio > 1.1 else "shrink" if ratio < 0.9 else "stable"
    bins[r["mask"], r["method"], change].append(r)
    if r["mask"] == "sam":
        bins[
            "sam",
            r["method"],
            "source_discrepancy_over_25" if discrepancy > 0.25 else "source_within_25",
        ].append(r)
summary = []
for (mask, method, group), subset in sorted(bins.items()):
    errors = [float(r["ape"]) for r in subset]
    summary.append(
        dict(
            mask=mask,
            method=method,
            group=group,
            n=len(errors),
            mean_ape=np.mean(errors),
            median_ape=np.median(errors),
        )
    )
write(out / "strata.csv", summary)

# The original use case is enlargement. Use the same resampling unit as the main study.
rng = np.random.default_rng(2026)
contrasts = []
for mask in ("annotation", "sam"):
    for group in ("growth", "stable", "shrink"):
        paired = defaultdict(list)
        fixed = {r["case"]: float(r["ape"]) for r in bins[mask, "fixed", group]}
        for r in bins[mask, "combined", group]:
            paired[r["pair"]].append(float(r["ape"]) - fixed[r["case"]])
        draws = rng.integers(0, len(paired), (10000, len(paired)))
        counts = np.array([len(a) for a in paired.values()])
        sums = np.array([sum(a) for a in paired.values()])
        deltas = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        lo, hi = np.quantile(deltas, [0.025, 0.975])
        contrasts.append(
            dict(
                mask=mask,
                group=group,
                n=len(fixed),
                pairs=len(paired),
                delta=sums.sum() / counts.sum(),
                lo=lo,
                hi=hi,
            )
        )
write(out / "change_contrasts.csv", contrasts)
