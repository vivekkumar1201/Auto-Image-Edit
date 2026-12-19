"""Recompute Tables 3 and 5 of the depth-layered size-translation manuscript from moves.csv."""
import csv, sys
from collections import defaultdict
from statistics import mean, median
from pathlib import Path
repo = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(repo / "experiments/scale/results/moves.csv")))
ratio = {r["case"]: int(r["target_width"]) / int(r["true_source_width"]) for r in rows}
def grp(c):
    v = ratio[c]; return "toward" if v > 1.1 else "away" if v < 1 / 1.1 else "level"
out = defaultdict(list)
for r in rows:
    if r["ape"] == "": continue
    for g in ("all", grp(r["case"])):
        out[(r["mask"], r["method"], g)].append(float(r["ape"]))
w = csv.writer(sys.stdout); w.writerow(["mask", "method", "group", "n", "mean", "median", "within10"])
for (m, meth, g), v in sorted(out.items()):
    w.writerow([m, meth, g, len(v), round(mean(v), 2), round(median(v), 2), sum(x <= 10 for x in v)])
