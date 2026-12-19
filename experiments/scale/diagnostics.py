"""Measure reciprocal consistency and sensitivity to the supplied endpoint."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from evaluate import fold, read_case, width, write
from prepare import names

from scale_model import anchor, measure


def diagnostics(data, cache, out):
    models = json.loads((out / "weights.json").read_text())
    with (out / "moves.csv").open() as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["case"], r["mask"], r["method"]): r for r in rows}
    cycles = []
    for r in rows:
        if not r["case"].endswith("_1") or not r["scale"]:
            continue
        reverse = lookup.get((r["pair"] + "_2", r["mask"], r["method"]))
        if reverse and reverse["scale"]:
            value = float(r["scale"]) * float(reverse["scale"])
            cycles.append(
                dict(
                    pair=r["pair"],
                    mask=r["mask"],
                    method=r["method"],
                    abs_cycle_log=abs(math.log(value)),
                )
            )
    write(out / "cycles.csv", cycles)
    errors = []
    for name in names(data):
        depth, annotated, sam, _, truth, _ = read_case(data, cache, name, False)
        tx, ty = anchor(truth)
        for mode, mask in [("annotation", annotated), ("sam", sam)]:
            for dx, dy in [(0, 0), (-5, 0), (5, 0), (0, -5), (0, 5)]:
                target = (
                    np.clip(tx + dx, 0, depth.shape[1] - 1),
                    np.clip(ty + dy, 0, depth.shape[0] - 1),
                )
                cues = measure(depth, anchor(mask), target)
                for method, coefficients in [
                    ("symmetric", [1, 0]),
                    ("combined", models[str(fold(name))]["combined"]),
                ]:
                    ratio = width(mask) * cues.scale(coefficients) / width(truth)
                    errors.append(
                        dict(
                            case=name,
                            mask=mode,
                            method=method,
                            dx=dx,
                            dy=dy,
                            ape=100 * abs(ratio - 1),
                        )
                    )
    write(out / "offsets.csv", errors)
    for mode in ("annotation", "sam"):
        for method in (
            "fixed",
            "cursor",
            "cursor_or_fixed",
            "support",
            "symmetric",
            "depth_fit",
            "vertical_fit",
            "combined",
        ):
            c = [r["abs_cycle_log"] for r in cycles if r["mask"] == mode and r["method"] == method]
            e = [
                r["ape"]
                for r in errors
                if r["mask"] == mode and r["method"] == method and (r["dx"] or r["dy"])
            ]
            print(mode, method, len(c), round(np.mean(c), 4), round(np.mean(e), 2) if e else "n/a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "cache", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    diagnostics(args.data, args.cache, args.out)
