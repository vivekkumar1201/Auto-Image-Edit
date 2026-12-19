"""Amendment 3 (post hoc, exploratory): learned-sigma conformal (U2) vs constant-width conformal (U3).

See docs/v2/PREREGISTRATION.md, Amendment 3. Inputs: Amendment 2 "both" variant and its per-fold selection.

PYTHONPATH=. python experiments/v2/amendment3.py experiments/v2/results/amendment3
"""
import argparse, csv, json, math, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase5 import CANDIDATES, load
from fit_artifact import amended
from calibrate_uncertainty import predict
from translation_v2.calibration import Calibrator

RES = REPO / "experiments/v2/results"
ALPHAS = {"80": 0.2, "95": 0.05}


def conformal_q(scores, alpha):
    s = np.sort(scores); n = len(s)
    return float(s[min(math.ceil((n + 1) * (1 - alpha)), n) - 1])


def folds_data(records, cfgs):
    """Per outer fold: inner out-of-fold residuals (calibration pool) and held-out predictions. Computed once."""
    out = []
    for k in range(5):
        train = [r for r in records if r["fold"] != k]; test = [r for r in records if r["fold"] == k]
        cal = []
        for j in sorted({r["fold"] for r in train}):
            cal += predict(cfgs[k], [r for r in train if r["fold"] != j], [r for r in train if r["fold"] == j])
        out.append((cal, predict(cfgs[k], train, test)))
    return out


def evaluate(data, perm):
    """perm: pair id -> rank; halves alternate over ranks (Calibrator's own rule applied to the ranks)."""
    e_all, res = [], {m: {a: [] for a in ALPHAS} for m in ("U2", "U3_half", "U3_all")}
    for cal, test in data:
        groups = [perm[p["pair"]] for p in cal]
        resid = np.array([p["y_hat"] - p["y"] for p in cal])
        c = Calibrator().fit([p["phi"] for p in cal], resid, groups=groups)
        order = {g: i for i, g in enumerate(sorted(set(groups)))}
        score_half = np.array([order[g] % 2 == 1 for g in groups])
        for p in test:
            e = abs(p["y_hat"] - p["y"]); s1 = float(c.sd(p["phi"])[0])
            for a, al in ALPHAS.items():
                res["U2"][a].append((e <= c.quantile(al) * s1, 2 * c.quantile(al) * s1))
                q = conformal_q(np.abs(resid[score_half]), al); res["U3_half"][a].append((e <= q, 2 * q))
                q = conformal_q(np.abs(resid), al); res["U3_all"][a].append((e <= q, 2 * q))
    return {m: {a: dict(cov=float(np.mean([v[0] for v in res[m][a]])), width=float(np.mean([v[1] for v in res[m][a]])))
                for a in ALPHAS} for m in res}


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    records = load(RES / "hypotheses_res_h3_a2.json")
    sel = json.loads((RES / "amendment2/selection.json").read_text())["both"]
    cands = amended(CANDIDATES)
    data = folds_data(records, {k: cands[sel[str(k)]["choice"]] for k in range(5)})
    pairs = sorted({p["pair"] for cal, _ in data for p in cal})
    rows = []
    for seed in range(0, 101):
        ids = pairs if seed == 0 else list(np.random.default_rng(seed).permutation(pairs))
        r = evaluate(data, {p: i for i, p in enumerate(ids)})
        rows.append(dict(assignment=seed, **{f"{m}_{k}{a}": r[m][a][k] for m in r for a in ALPHAS for k in ("cov", "width")}))
    with open(out / "assignments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    rnd = rows[1:]; col = lambda k: np.array([r[k] for r in rnd])
    summ = dict(n_assignments=len(rnd), assignment0=rows[0])
    for m in ("U2", "U3_half", "U3_all"):
        for a in ALPHAS:
            for k in ("cov", "width"):
                v = col(f"{m}_{k}{a}")
                summ[f"{m}_{k}{a}"] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
    for m in ("U3_half", "U3_all"):
        for a in ALPHAS:
            summ[f"{m}_narrower_than_U2_{a}"] = int(np.sum(col(f"{m}_width{a}") < col(f"U2_width{a}")))
            summ[f"{m}_cov_at_least_U2_{a}"] = int(np.sum(col(f"{m}_cov{a}") >= col(f"U2_cov{a}") - 1e-12))
    summ["U2_width95_over_3"] = int(np.sum(col("U2_width95") > 3))
    h = summ
    summ["decision_rule_met"] = bool(h["U3_half_narrower_than_U2_95"] >= 50
                                     and h["U3_half_cov95"]["median"] >= h["U2_cov95"]["median"] - 0.01)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "assignment0"}, indent=1))
    print("assignment0", rows[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    main(ap.parse_args().out)
