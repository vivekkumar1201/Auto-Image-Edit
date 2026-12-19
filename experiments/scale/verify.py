"""Audit exported measurements without downloading images or starting inference."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def check_geometry(root):
    moves = read(root / "moves.csv")
    folds = defaultdict(set)
    completed = {}
    groups = defaultdict(list)
    for row in moves:
        pair = row["case"].split("_")[0]
        assert row["pair"] == pair
        folds[pair].add(int(row["fold"]))
        groups[row["mask"], row["method"]].append(row)
        if not row["scale"]:
            assert not row["ape"] and row["hit"] == "0"
            continue
        ratio = float(row["scale"]) * int(row["source_width"]) / int(row["target_width"])
        assert math.isclose(float(row["ape"]), 100 * abs(ratio - 1), abs_tol=1e-8)
        assert int(row["hit"]) == (abs(ratio - 1) <= 0.10 + 1e-10)
        completed[row["case"], row["mask"], row["method"]] = row
    assert len(folds) == 100 and all(v == {(int(k[1:]) - 1) % 5} for k, v in folds.items())
    assert len(groups) == 16
    summaries = read(root / "summary.csv")
    assert len(summaries) == 16
    for item in summaries:
        rows = groups[item["mask"], item["method"]]
        assert len(rows) == len({r["case"] for r in rows}) == 162
        done = [r for r in rows if r["scale"]]
        assert len(done) == int(item["completed"])
        assert int(item["hits"]) == sum(int(r["hit"]) for r in rows)
        for metric in ("ape", "abs_log", "iou", "diou"):
            assert math.isclose(mean(float(r[metric]) for r in done), float(item["mean_" + metric]))
        assert math.isclose(median(float(r["ape"]) for r in done), float(item["median_ape"]))
    return completed


def verify(root):
    done = check_geometry(root)
    check_geometry(root / "visible")
    audited = read(root / "render_audit.csv")
    assert len(done) == len(audited)
    for row in audited:
        score = done.pop((row["case"], row["mask"], row["method"]))
        assert row["iou"] == score["iou"] and int(row["changed_outside"]) == 0
        if row["mask"] == "annotation":
            assert float(row["untouched_source_fraction"]) == 0
    assert not done
    for region in ("background", "vacated"):
        groups = defaultdict(list)
        for r in read(root / "rgb_errors.csv"):
            if r["region"] == region:
                groups[r["case"]].append(r)
        assert len(groups) == 162
        for cases in groups.values():
            assert len(cases) == 5 and len({r["pixels"] for r in cases}) == 1
    weights = json.loads((root / "weights.json").read_text())
    deployed = json.loads((Path(__file__).resolve().parents[2] / "scale_weights.json").read_text())
    assert deployed["combined"] == weights["all_data_fit"]["combined"]
    print(
        f"Checked both geometry runs, {len(audited)} RGB renders, photometric regions and deployment weights."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    verify(parser.parse_args().results)
