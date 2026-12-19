"""Fit the deployable V2 estimator on all 162 ReS moves (annotated masks) and save it as JSON.

The configuration is chosen exactly as E12's inner loop (phase5.select) but over all 5 folds. The conformal
calibrator is fitted on leave-one-fold-out residuals of that configuration. No held-out test exists after this:
every ReS number for this artefact is in-sample. Use Phase 5 (cross-validated) numbers to describe accuracy.

Deployed (Amendment 2: H23 gate features, identity/continuity d0 = 0.05, pair-split calibration):
PYTHONPATH=. python experiments/v2/fit_artifact.py experiments/v2/results/hypotheses_res_h3_a2.json \
    studio_assets/v2_estimator.json --amendment2 --constant-interval
Registered (pre-amendment) artefact, kept for reproduction:
PYTHONPATH=. python experiments/v2/fit_artifact.py experiments/v2/results/hypotheses_res_h3.json \
    experiments/v2/results/v2_estimator_registered.json
"""
import argparse, json, subprocess, sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_uncertainty import predict
import phase5
from phase5 import CANDIDATES, load, select
from translation_v2.calibration import Calibrator
from translation_v2.estimator import Estimator


D0 = 0.05  # Amendment 2, A2.2


def amended(cands, d0=D0):
    return {k: replace(c, identity_d0=d0) for k, c in cands.items()}


def main(hyp, out, amendment2=False, constant_interval=False):
    recs = load(hyp)
    cands = amended(CANDIDATES) if amendment2 else CANDIDATES
    phase5.CANDIDATES = cands   # phase5.select reads the module-level candidate set
    try:
        choice, scores = select(recs)
    finally:
        phase5.CANDIDATES = CANDIDATES
    cfg = cands[choice]
    cal = []
    for k in range(5):
        cal += predict(cfg, [r for r in recs if r["fold"] != k], [r for r in recs if r["fold"] == k])
    calib = Calibrator(mode="constant" if constant_interval else "learned").fit([p["phi"] for p in cal], [p["y_hat"] - p["y"] for p in cal],
                            groups=[p["pair"] for p in cal] if amendment2 else None)
    est = Estimator(cfg).fit([(r["hyps"], r["ctx"], r["y"]) for r in recs])
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out.write_text(json.dumps(dict(
        description="V2 apparent-scale estimator fitted on ReS (162 moves, annotated masks); see docs/v2/PHASE6_ONDEVICE.md"
                    + ("; Amendment 2 (docs/v2/PREREGISTRATION.md)" if amendment2 else "; registered, pre-Amendment 2"),
        amendment2=amendment2, interval="constant width (Amendment 3)" if constant_interval else "learned sigma",
        config_name=choice, selection_scores=scores, source_commit=rev, n_train=len(recs),
        estimator=est.to_dict(), calibrator=calib.to_dict()), indent=1))
    print(choice, {k: round(v, 4) for k, v in scores.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hypotheses", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--amendment2", action="store_true", help="identity/continuity d0 and pair-split calibration")
    ap.add_argument("--constant-interval", action="store_true", help="constant-width conformal interval (Amendment 3)")
    a = ap.parse_args(); main(a.hypotheses, a.out, a.amendment2, a.constant_interval)
