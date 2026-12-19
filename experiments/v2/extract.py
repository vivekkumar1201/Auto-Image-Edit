"""Extract V2 hypotheses and drag context for every ReS move (annotated source masks).

Inference inputs: cached depth, source mask, drop q = bottom centre of the destination's full extent (the
benchmark's simulated drop, as experiments/scale/evaluate.py). The label y (annotated width ratio) is stored in a
separate field and is not passed to the hypothesis generator. Target width = full (amodal) extent where annotated,
as in experiments/scale/evaluate.py (fixed 2026-12-19; Phase 4 smoke runs used the visible width).
"""
import argparse, json, math, sys, zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import destination, fold, width
from scale_model import anchor
from translation_v2.hypotheses import generate


A2_GATE = ("horizon_dev", "src_support_q")   # added to H23 by Amendment 2 (A2.1)


def main(root, cache, out, horizons=None, seed_mode="name", registered=False):
    cal = json.loads(horizons.read_text()) if horizons else {}
    records = []
    for f in sorted(cache.glob("*.npz")):
        name = f.stem
        with np.load(f) as z:
            depth, mask = z["depth"], z["annotation"]
        truth, extent, amodal = destination(root, name, depth.shape)
        q = anchor(extent)
        seed = {"name": zlib.crc32(name.encode()), "drop": zlib.crc32(repr(tuple(int(v) for v in q)).encode())}.get(seed_mode)
        rng = np.random.default_rng(int(seed_mode) if seed is None else seed)
        hz = (np.array(cal[name]["lam"]), np.array(cal[name]["cov"])) if name in cal else None
        hyps, ctx = generate(depth, mask, q, rng=rng, horizon=hz)
        if registered:   # reproduce the pre-Amendment-2 file: H23 without the gate features
            for h in hyps:
                if h.name == "H23":
                    h.features = {k: v for k, v in h.features.items() if k not in A2_GATE}
        records.append(dict(case=name, pair=name.split("_")[0], fold=fold(name), amodal=amodal,
                            hypotheses=[asdict(h) for h in hyps], context=ctx,
                            label=dict(y=math.log(width(extent) / width(mask)), source_width=width(mask),
                                       target_width=width(extent), visible_target_width=width(truth))))
    out.write_text(json.dumps(records, indent=0, default=float))
    n2 = [sum(h["name"] == "H2" for h in r["hypotheses"]) for r in records]
    print(f"{len(records)} moves; H1 present {sum(any(h['name']=='H1' for h in r['hypotheses']) for r in records)}; "
          f"H2 planes per move: mean {np.mean(n2):.2f}, none {sum(v == 0 for v in n2)}, >=2 {sum(v >= 2 for v in n2)}; "
          f"H3 {sum(any(h['name']=='H3' for h in r['hypotheses']) for r in records)}, "
          f"H23 {sum(any(h['name']=='H23' for h in r['hypotheses']) for r in records)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path); ap.add_argument("cache", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--horizons", type=Path, help="GeoCalib output of calibrate.py (enables H3/H23)")
    ap.add_argument("--seed-mode", default="name", help="RANSAC seed: name (default, as Phase 5), drop (as the app), or an integer")
    ap.add_argument("--registered", action="store_true",
                    help="write the registered (pre-Amendment 2) hypotheses: H23 without its gate features")
    a = ap.parse_args(); main(a.data, a.cache, a.out, a.horizons, a.seed_mode, a.registered)
