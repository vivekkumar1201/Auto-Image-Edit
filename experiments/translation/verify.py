"""Independent arithmetic checks on the released CSVs. No model downloads required."""

import csv
import math
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent / "results"
repo = root.parents[2]


def read(name):
    with (root / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def check():
    with (repo / "experiments/scale/results/moves.csv").open() as stream:
        earlier = {(r["case"], r["mask"], r["method"]): r for r in csv.DictReader(stream)}
    photos = read("photos")
    assert len(photos) == 162 * 3 * 8
    for r in photos:
        if r["selection"] != "box10" and r["method"] in (
            "fixed",
            "cursor_or_fixed",
            "combined",
            "depth_fit",
        ):
            old = earlier[
                r["case"], {"annotated": "annotation", "point": "sam"}[r["selection"]], r["method"]
            ]
            for k in ("ape", "iou", "scale"):
                assert math.isclose(float(old[k]), float(r[k]), abs_tol=1e-8)
        assert math.isclose(1 / (1 + float(r["axial"])), float(r["scale"]))
    for r in read("photos_summary"):
        g = [
            v
            for v in photos
            if v["selection"] == r["selection"]
            and v["method"] == r["method"]
            and r["group"] in ("all", v["group"])
        ]
        for k in ("ape", "centroid_px", "iou"):
            assert math.isclose(mean(float(v[k]) for v in g if v[k]), float(r[k]))
    rows = read("foreground")
    assert len(rows) == 162 * 3 * 8
    for item in read("foreground_summary"):
        threshold = {
            "greater": lambda v: v > 1,
            "grow": lambda v: v > 1.1,
            "wrong_direction": lambda v: v < 0.9,
        }[item["group"]]
        g = [
            r
            for r in rows
            if r["method"] == item["method"]
            and r["selection"] == item["selection"]
            and threshold(float(r["width_ratio"]))
        ]
        assert len(g) == int(item["n"])
        assert math.isclose(mean(float(r["ape"]) for r in g), float(item["mean_ape"]))
        assert sum(int(r["hit"]) for r in g) == int(item["hits"])
    fits = json.loads((root / "foreground_fits.json").read_text())
    assert (
        fits["all_data_fit"]["spread"]
        == json.loads((repo / "scale_weights.json").read_text())["foreground_spread"]
    )
    for split in ["synthetic", "stress"]:
        rows = read(split)
        assert len(rows) == 200 * 5 * 11
        observed = {}
        for r in rows:
            delta = tuple(float(r["d" + a]) for a in "xyz")
            truth = tuple(float(r["true_d" + a]) for a in "xyz")
            assert math.isclose(math.dist(delta, truth), float(r["vector_m"]), abs_tol=1e-8)
            if r["scene"] in ("front", "hidden"):
                key = r["case"], r["method"]
                assert observed.setdefault(key, delta) == delta
        for item in read(split + "_summary"):
            g = [r for r in rows if r["method"] == item["method"] and r["scene"] == item["scene"]]
            assert len(g) == 200
            for k in ("vector_m", "axial_m", "midpoint_px", "ape"):
                assert math.isclose(mean(float(r[k]) for r in g), float(item[k]))
    print(
        "Verified 3,888 photographic rows, 3,888 direction comparisons and 22,000 synthetic rows."
    )


if __name__ == "__main__":
    check()
