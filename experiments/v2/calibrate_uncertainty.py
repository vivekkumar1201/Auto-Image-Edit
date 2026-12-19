"""Amendment 1 (post hoc, exploratory): calibrate E12's uncertainty. See docs/v2/PREREGISTRATION.md.

PYTHONPATH=. python experiments/v2/calibrate_uncertainty.py experiments/v2/results/hypotheses_res_h3.json \
    experiments/v2/results/phase5/selection.json experiments/v2/results/phase5_calibration
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase5 import CANDIDATES, boot_index, load, risk_coverage
from translation_v2.calibration import Calibrator, features
from translation_v2.estimator import Estimator


def predict(cfg, train, test):
    est = Estimator(cfg).fit([(r["hyps"], r["ctx"], r["y"]) for r in train])
    out = []
    for r in test:
        e = est.predict(r["hyps"], r["ctx"])
        out.append(dict(case=r["case"], pair=r["pair"], y=r["y"], y_hat=e.log_scale, sd0=e.sd,
                        phi=features(e, r["hyps"], r["ctx"])))
    return out


def aurc(err, sd):
    return float(np.mean(risk_coverage(err, sd)[:, 1]))


def main(hyp, selection, out):
    out.mkdir(parents=True, exist_ok=True)
    recs, sel = load(hyp), json.loads(Path(selection).read_text())
    rows = []
    for k in range(5):
        cfg = CANDIDATES[sel[str(k)]["choice"]]
        train = [r for r in recs if r["fold"] != k]; test = [r for r in recs if r["fold"] == k]
        cal = []
        for j in sorted({r["fold"] for r in train}):   # inner out-of-fold residuals (outer fold k never seen)
            cal += predict(cfg, [r for r in train if r["fold"] != j], [r for r in train if r["fold"] == j])
        c = Calibrator().fit([p["phi"] for p in cal], [p["y_hat"] - p["y"] for p in cal])
        for p in predict(cfg, train, test):
            s1 = float(c.sd(p["phi"])[0])
            row = dict(case=p["case"], pair=p["pair"], fold=k, y=p["y"], y_hat=p["y_hat"], sd0=p["sd0"], sd1=s1)
            for a in (0.2, 0.05):
                q = c.quantile(a)
                row[f"lo{int(100*(1-a))}"], row[f"hi{int(100*(1-a))}"] = p["y_hat"] - q * s1, p["y_hat"] + q * s1
            rows.append(row)
    with open(out / "calibrated.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)

    y = np.array([r["y"] for r in rows]); yh = np.array([r["y_hat"] for r in rows]); e = yh - y; ae = np.abs(e)
    s0 = np.array([r["sd0"] for r in rows]); s1 = np.array([r["sd1"] for r in rows])
    nll = lambda s: float(np.mean(0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * (e / s) ** 2))
    gcov = lambda s, z: float(np.mean(ae <= z * s))
    res = dict(n=len(rows), mean_abs=float(ae.mean()),
               U0=dict(cov80=gcov(s0, 1.2816), cov95=gcov(s0, 1.96), width80=float(np.mean(2 * 1.2816 * s0)),
                       width95=float(np.mean(2 * 1.96 * s0)), nll=nll(s0), aurc=aurc(ae, s0),
                       risk_at_50=float(risk_coverage(ae, s0)[len(ae) // 2 - 1, 1])),
               U1=dict(cov80=gcov(s1, 1.2816), cov95=gcov(s1, 1.96), width80=float(np.mean(2 * 1.2816 * s1)),
                       width95=float(np.mean(2 * 1.96 * s1)), nll=nll(s1), aurc=aurc(ae, s1),
                       risk_at_50=float(risk_coverage(ae, s1)[len(ae) // 2 - 1, 1])),
               U2=dict(cov80=float(np.mean([(r["lo80"] <= r["y"] <= r["hi80"]) for r in rows])),
                       cov95=float(np.mean([(r["lo95"] <= r["y"] <= r["hi95"]) for r in rows])),
                       width80=float(np.mean([r["hi80"] - r["lo80"] for r in rows])),
                       width95=float(np.mean([r["hi95"] - r["lo95"] for r in rows]))),
               oracle_aurc=aurc(ae, ae), random_aurc=float(ae.mean()))
    B = boot_index([r["pair"] for r in rows])
    d = np.array([aurc(ae[i], s1[i]) - aurc(ae[i], s0[i]) for i in B])
    res["aurc_U1_minus_U0"] = dict(diff=res["U1"]["aurc"] - res["U0"]["aurc"], lo=float(np.percentile(d, 2.5)),
                                   hi=float(np.percentile(d, 97.5)))
    rc = [dict(method=m, coverage=c_, risk=r_) for m, s in (("U0", s0), ("U1", s1), ("oracle", ae))
          for c_, r_ in risk_coverage(ae, s)]
    with open(out / "risk_coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "coverage", "risk"], lineterminator="\n"); w.writeheader(); w.writerows(rc)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hypotheses", type=Path); ap.add_argument("selection", type=Path); ap.add_argument("out", type=Path)
    a = ap.parse_args(); main(a.hypotheses, a.selection, a.out)
