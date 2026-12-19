"""Fit the deployable V2 estimator on all 162 ReS moves (annotated masks) and save it as JSON.

The configuration is chosen exactly as E12's inner loop (phase5.select) but over all 5 folds. The conformal
calibrator is fitted on leave-one-fold-out residuals of that configuration. No held-out test exists after this:
every ReS number for this artefact is in-sample. Use Phase 5 (cross-validated) numbers to describe accuracy.

PYTHONPATH=. python experiments/v2/fit_artifact.py experiments/v2/results/hypotheses_res_h3.json studio_assets/v2_estimator.json
"""
import argparse, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_uncertainty import predict
from phase5 import CANDIDATES, load, select
from translation_v2.calibration import Calibrator
from translation_v2.estimator import Estimator


def main(hyp, out):
    recs = load(hyp)
    choice, scores = select(recs)
    cfg = CANDIDATES[choice]
    cal = []
    for k in range(5):
        cal += predict(cfg, [r for r in recs if r["fold"] != k], [r for r in recs if r["fold"] == k])
    calib = Calibrator().fit([p["phi"] for p in cal], [p["y_hat"] - p["y"] for p in cal])
    est = Estimator(cfg).fit([(r["hyps"], r["ctx"], r["y"]) for r in recs])
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out.write_text(json.dumps(dict(
        description="V2 apparent-scale estimator fitted on ReS (162 moves, annotated masks); see docs/v2/PHASE6_ONDEVICE.md",
        config_name=choice, selection_scores=scores, source_commit=rev, n_train=len(recs),
        estimator=est.to_dict(), calibrator=calib.to_dict()), indent=1))
    print(choice, {k: round(v, 4) for k, v in scores.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hypotheses", type=Path); ap.add_argument("out", type=Path)
    a = ap.parse_args(); main(a.hypotheses, a.out)
