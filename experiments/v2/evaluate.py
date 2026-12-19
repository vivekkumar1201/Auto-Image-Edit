"""Pair-grouped 5-fold evaluation of V2 configurations and baselines on extracted ReS hypotheses.

Automatic protocol only (no intent, no truth at inference). The primary metric, fixed in
docs/v2/FORMULATION.md section 9, is mean |y_hat - y| on held-out folds.
Fold assignment is the repository's: (pair index - 1) mod 5, so both directions of a pair share a fold.
"""
import argparse, csv, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from translation_v2.estimator import Config, Estimator
from translation_v2.hypotheses import Hypothesis


REPO = Path(__file__).resolve().parents[2]


def released_symmetric():
    rows = csv.DictReader(open(REPO / "experiments/scale/results/moves.csv"))
    return {r["case"]: math.log(float(r["scale"])) for r in rows if r["mask"] == "annotation" and r["method"] == "symmetric"}


def load(path):
    sym = released_symmetric()
    out = []
    for r in json.loads(Path(path).read_text()):
        hyps = [Hypothesis(**h) for h in r["hypotheses"]]
        out.append(dict(case=r["case"], pair=r["pair"], fold=r["fold"], hyps=hyps, ctx=r["context"], y=r["label"]["y"],
                        sym=sym[r["case"]]))
    return out


def h1(r):
    return next(h.x for h in r["hyps"] if h.name == "H1")


def baselines(train, test):
    """Closed-form baselines fitted on training folds. E1/E2 use the released symmetric depth ratio exactly."""
    x = np.array([r["sym"] for r in train]); y = np.array([r["y"] for r in train])
    a = float(x @ y / (x @ x))
    m = float(np.mean(y))
    preds = {}
    for r in test:
        p = dict(E0_fixed=0.0, E1_raw_depth=r["sym"], E2_depth_fit=a * r["sym"], E6_constant=m)
        planes = [h.x for h in r["hyps"] if h.name in ("H1", "H2")]
        p["E9_equal_weight"] = float(np.mean(planes))
        preds[r["case"]] = p
    return preds


CONFIGS = {
    "V2_prior_only": Config(types=()),
    "V2_H1": Config(types=("H1",)),
    "V2_H1_homosc": Config(types=("H1",), heteroscedastic=False),
    "V2_H1H2": Config(types=("H1", "H2")),
    "V2_H1H2_nogain": Config(types=("H1", "H2"), calibrate_gain=False),
}
# Horizon configurations: used only when the hypotheses file contains H3 (extract.py --horizons).
CONFIGS_H3 = {
    "V2_H1H3_nogain": Config(types=("H1", "H3"), calibrate_gain=False),
    "V2_all_nogain": Config(types=("H1", "H2", "H3", "H23"), calibrate_gain=False),
    "V2_all": Config(types=("H1", "H2", "H3", "H23")),
}


def run(records, configs=CONFIGS, shuffle_seed=None):
    rows = []
    for k in range(5):
        train = [r for r in records if r["fold"] != k]
        test = [r for r in records if r["fold"] == k]
        if shuffle_seed is not None:  # leakage check: destroy the label-feature relation in training only
            ys = np.random.default_rng(shuffle_seed + k).permutation([r["y"] for r in train])
            train = [dict(r, y=float(v)) for r, v in zip(train, ys)]
        base = baselines(train, test)
        fitted = {n: Estimator(c).fit([(r["hyps"], r["ctx"], r["y"]) for r in train]) for n, c in configs.items()}
        for r in test:
            row = dict(case=r["case"], pair=r["pair"], fold=k, y=r["y"], **base[r["case"]])
            for n, est in fitted.items():
                e = est.predict(r["hyps"], r["ctx"])
                row[n] = e.log_scale
                row[n + "_sd"] = e.sd
                row[n + "_p"] = e.probability
            rows.append(row)
    return rows


def methods(rows):
    return [k for k in rows[0] if k not in ("case", "pair", "fold", "y") and not k.endswith(("_sd", "_p"))]


def summary(rows):
    y = np.array([r["y"] for r in rows])
    out = []
    for m in methods(rows):
        e = np.abs(np.array([r[m] for r in rows]) - y)
        ape = 100 * np.abs(np.exp(np.array([r[m] for r in rows]) - y) - 1)
        out.append(dict(method=m, n=len(e), mean_abs_log=float(e.mean()), median_ape=float(np.median(ape)),
                        hits10=int((ape <= 10 + 1e-9).sum())))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hypotheses", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--shuffle", type=int, default=None, help="leakage check: shuffle training labels")
    a = ap.parse_args()
    recs = load(a.hypotheses)
    cfg = dict(CONFIGS, **CONFIGS_H3) if any(h.name == "H3" for r in recs for h in r["hyps"]) else CONFIGS
    rows = run(recs, configs=cfg, shuffle_seed=a.shuffle)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    for s in summary(rows):
        print(f"{s['method']:18} mean|dlog| {s['mean_abs_log']:.4f}  medAPE {s['median_ape']:6.2f}  hits {s['hits10']}")
