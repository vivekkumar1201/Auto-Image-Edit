"""Audit exported measurements without downloading images or starting inference."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles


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


def verify_prompts(root):
    rows = read(root / "prompt_moves.csv")
    by_key = {(r["case"], r["prompt"], r["rule"]): r for r in rows}
    assert len(rows) == len(by_key) == 162 * 4 * 4
    point = {r["case"]: r for r in rows if r["prompt"] == "point" and r["rule"] == "combined"}
    assert len(point) == 162
    for fold in range(5):
        training = [float(r["point_score"]) for r in point.values() if int(r["fold"]) != fold]
        q25 = quantiles(training, n=4, method="inclusive")[0]
        for r in rows:
            if int(r["fold"]) != fold:
                continue
            assert int(r["fold"]) == (int(r["pair"][1:]) - 1) % 5
            assert math.isclose(float(r["q25"]), q25)
            assert int(r["review25"]) == int(float(r["point_score"]) < float(r["q25"]))
            assert int(r["remnant"]) == int(float(r["untouched"]) > 0.10)
    for item in read(root / "prompt_changes.csv"):
        deltas = []
        for name, row in point.items():
            ratio = int(row["target_width"]) / int(row["true_width"])
            group = "growth" if ratio > 1.1 else "shrink" if ratio < 0.9 else "stable"
            if item["change"] in ("all", group):
                deltas.append(float(by_key[name, "box10", "combined"]["ape"]) - float(row["ape"]))
        assert int(item["n"]) == len(deltas)
        assert math.isclose(mean(deltas), float(item["delta"]))
        assert sum(d < 0 for d in deltas) == int(item["better"])
        assert sum(d > 0 for d in deltas) == int(item["worse"])
    summary = read(root / "prompt_summary.csv")
    assert len(summary) == 24
    for item in summary:
        prompt = item["prompt"]
        group = []
        for name, row in point.items():
            p = prompt
            if prompt in ("review", "review25"):
                p = "box10" if int(row[prompt]) else "point"
            group.append(by_key[name, p, item["rule"]])
        assert int(item["boxes"]) == sum(r["prompt"] != "point" for r in group)
        assert math.isclose(float(item["mean_ape"]), mean(float(r["ape"]) for r in group))
        assert int(item["hits"]) == sum(int(r["hit"]) for r in group)
        assert int(item["remnants"]) == sum(int(r["remnant"]) for r in group)
    rgb = read(root / "prompt_rgb_errors.csv")
    assert len(rgb) == 162 * 3 * 2
    values = {(r["case"], r["prompt"], r["region"]): r for r in rgb}
    for name, r in point.items():
        for region in ("background", "vacated"):
            original = values[name, "box10" if int(r["review25"]) else "point", region]
            assert values[name, "review25", region] == dict(original, prompt="review25")
    for item in read(root / "prompt_rgb_summary.csv"):
        group = [r for r in rgb if (r["prompt"], r["region"]) == (item["prompt"], item["region"])]
        assert len(group) == 162
        pixels = sum(int(r["pixels"]) for r in group)
        mse = sum(int(r["sse"]) for r in group) / (3 * pixels)
        assert math.isclose(float(item["psnr_db"]), 10 * math.log10(255**2 / mse))


def verify(root):
    verify_prompts(root)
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
        f"Checked prompt comparisons, both geometry runs, {len(audited)} RGB renders, photometric regions and deployment weights."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    verify(parser.parse_args().results)
