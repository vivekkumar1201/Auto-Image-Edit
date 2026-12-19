"""Verify that the V2 depth cache reproduces the released baseline scales (annotated masks)."""
import csv, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import destination
from scale_model import anchor, measure
from placement import placement_geometry

root, cache = Path(sys.argv[1]), Path(sys.argv[2])
repo = Path(__file__).resolve().parents[2]
ref = {(r["case"], r["method"]): r["scale"] for r in csv.DictReader(open(repo / "experiments/scale/results/moves.csv")) if r["mask"] == "annotation"}
worst, n = 0.0, 0
for f in sorted(cache.glob("*.npz")):
    name = f.stem
    with np.load(f) as z:
        depth, mask = z["depth"], z["annotation"]
    _, extent, _ = destination(root, name, depth.shape)
    q = anchor(extent)
    c = measure(depth, anchor(mask), q)
    got = {"symmetric": c.source_z / c.target_z}
    try:
        got["cursor"] = placement_geometry(depth, mask, anchor(mask))[1] / float(depth[q[1], q[0]])
    except ValueError:
        got["cursor"] = None
    for m, v in got.items():
        r = ref[(name, m)]
        if (v is None) != (r == ""):
            raise SystemExit(f"abstention mismatch {name} {m}")
        if v is not None:
            worst = max(worst, abs(math.log(v / float(r)))); n += 1
print(f"compared {n} scales; max |log ratio| vs released rows = {worst:.2e}")
