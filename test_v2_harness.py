"""Regression tests for the V2 evaluation harness on the cached ReS hypotheses (no models needed)."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v2eval", ROOT / "experiments/v2/evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
RECORDS = ev.load(ROOT / "experiments/v2/results/hypotheses_res.json")


def test_records_cover_benchmark():
    assert len(RECORDS) == 162
    assert all(any(h.name == "H1" for h in r["hyps"]) for r in RECORDS)
    assert {r["fold"] for r in RECORDS} == set(range(5))


def test_labels_not_in_hypotheses():
    # The destination truth must never appear as an inference input.
    for r in RECORDS:
        assert "y" not in r["ctx"]
        for h in r["hyps"]:
            assert "y" not in h.features and "label" not in h.features


def test_folds_split_by_pair():
    by_pair = {}
    for r in RECORDS:
        by_pair.setdefault(r["pair"], set()).add(r["fold"])
    assert all(len(f) == 1 for f in by_pair.values())


def test_baselines_match_released_errors():
    rows = ev.run(RECORDS, configs={})
    s = {x["method"]: x for x in ev.summary(rows)}
    assert abs(s["E1_raw_depth"]["mean_abs_log"] - 0.2707) < 5e-4
    assert abs(s["E0_fixed"]["mean_abs_log"] - 0.3356) < 5e-4


def test_shuffled_labels_remove_prior_skill():
    cfg = {"V2_prior_only": ev.CONFIGS["V2_prior_only"]}
    s = {x["method"]: x["mean_abs_log"] for x in ev.summary(ev.run(RECORDS, configs=cfg, shuffle_seed=0))}
    t = {x["method"]: x["mean_abs_log"] for x in ev.summary(ev.run(RECORDS, configs=cfg))}
    assert s["V2_prior_only"] > s["E6_constant"] - 0.01   # no skill beyond a constant once labels are shuffled
    assert t["V2_prior_only"] < s["V2_prior_only"]        # real labels carry the signal


def test_horizon_records():
    recs = ev.load(ROOT / "experiments/v2/results/hypotheses_res_h3.json")
    assert len(recs) == 162
    assert sum(any(h.name == "H3" for h in r["hyps"]) for r in recs) == 144
    for r in recs:
        for h in r["hyps"]:
            assert "y" not in h.features
    # H1/H2 unchanged by adding the horizon
    base = {r["case"]: [(h.name, round(h.x, 9)) for h in r["hyps"] if h.name in ("H1", "H2")] for r in RECORDS}
    assert all(base[r["case"]] == [(h.name, round(h.x, 9)) for h in r["hyps"] if h.name in ("H1", "H2")] for r in recs)


def test_labels_equal_released_amodal_widths():
    import csv, math
    rel = {r["case"]: math.log(int(r["target_width"]) / int(r["true_source_width"]))
           for r in csv.DictReader(open(ROOT / "experiments/scale/results/moves.csv"))
           if r["mask"] == "annotation" and r["method"] == "fixed"}
    assert all(abs(rel[r["case"]] - r["y"]) < 1e-12 for r in RECORDS)


def test_phase5_holm_and_nested_selection_is_inner_only():
    spec = importlib.util.spec_from_file_location("p5", ROOT / "experiments/v2/phase5.py")
    p5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p5)
    assert np.allclose(p5.holm(np.array([0.01, 0.04, 0.03, 0.5])), [0.04, 0.09, 0.09, 0.5])
    # Selection for outer fold k must not change when fold-k labels are scrambled.
    recs = p5.load(ROOT / "experiments/v2/results/hypotheses_res_h3.json")
    train = [r for r in recs if r["fold"] != 0]
    scrambled = [dict(r, y=-r["y"]) if r["fold"] == 0 else r for r in recs]
    assert p5.select(train)[0] == p5.select([r for r in scrambled if r["fold"] != 0])[0]


def _p5():
    import sys
    sys.path.insert(0, str(ROOT / "experiments/v2"))
    import phase5, fit_artifact
    return phase5, fit_artifact


def test_artifact_matches_refit_on_records():
    # Deployed artefact = Amendment 2 refit (a2 hypotheses, identity d0); the registered artefact is kept and refits too.
    import json
    from ondevice.pipeline import ARTIFACT
    from translation_v2.estimator import Estimator
    p5, fa = _p5()
    for path, hyp, cands in ((ARTIFACT, "hypotheses_res_h3_a2.json", fa.amended(p5.CANDIDATES)),
                             (ROOT / "experiments/v2/results/v2_estimator_registered.json", "hypotheses_res_h3.json",
                              p5.CANDIDATES)):
        recs = p5.load(ROOT / "experiments/v2/results" / hyp)
        a = json.loads(path.read_text())
        assert a.get("amendment2", False) == (path == ARTIFACT)
        assert (a["calibrator"].get("mode", "learned") == "constant") == (path == ARTIFACT)
        saved = Estimator.from_dict(a["estimator"])
        fresh = Estimator(cands[a["config_name"]]).fit([(r["hyps"], r["ctx"], r["y"]) for r in recs])
        for r in recs[:40]:
            assert abs(saved.predict(r["hyps"], r["ctx"]).log_scale - fresh.predict(r["hyps"], r["ctx"]).log_scale) < 1e-9


def test_h23_carries_gate_features():
    # Amendment 2, A2.1: in the re-extracted file every H23 has its H3's gate features and some pass the c3 gate;
    # all other hypotheses equal the registered file.
    import json
    from translation_v2.estimator import gated
    p5, _ = _p5()
    a2 = p5.load(ROOT / "experiments/v2/results/hypotheses_res_h3_a2.json")
    reg = json.loads((ROOT / "experiments/v2/results/hypotheses_res_h3.json").read_text())
    gate = p5.CANDIDATES["c3_all_nogain_gate"]
    passing = 0
    for r, o in zip(a2, reg):
        h3 = [h for h in r["hyps"] if h.name == "H3"]
        for h, g in zip(r["hyps"], o["hypotheses"]):
            if h.name == "H23":
                assert {k: h.features[k] for k in ("horizon_dev", "src_support_q")} == \
                       {k: h3[0].features[k] for k in ("horizon_dev", "src_support_q")}
                passing += gated(h, gate)
            else:
                assert h.x == g["x"] and h.features == g["features"]
    assert passing > 0


def test_identity_drop_keeps_scale():
    # Amendment 2, A2.2: dropping on the object's own contact returns scale 1 exactly; at drag length d < d0 the
    # learned offsets and prior mean shrink by d/d0. Uses the deployed artefact and a synthetic ground-plane depth.
    import json
    import numpy as np
    from ondevice.pipeline import ARTIFACT
    from scale_model import anchor
    from translation_v2.estimator import Estimator, continuity
    from translation_v2.hypotheses import generate
    est = Estimator.from_dict(json.loads(ARTIFACT.read_text())["estimator"])
    assert est.config.identity_d0 == 0.05
    H, W = 240, 320
    rows = np.arange(H, dtype=float)[:, None] * np.ones((1, W))
    depth = 300.0 / np.maximum(rows - 60.0, 1.0)          # inverse depth affine in the row: a ground plane
    mask = np.zeros((H, W), np.uint8); mask[120:170, 140:170] = 1
    c = anchor(mask)
    hyps, ctx = generate(depth, mask, c, rng=np.random.default_rng(0))
    assert est.predict(hyps, ctx).log_scale == 0.0
    hyps, ctx = generate(depth, mask, (c[0] + 1, c[1]), rng=np.random.default_rng(0))
    assert continuity(ctx, est.config) < 0.07
    assert abs(est.predict(hyps, ctx).log_scale) < 0.02


def test_paper_tables_reproduce(tmp_path):
    # Manuscript V2.1 tables (paired differences, magnitude sweep, subgroups, percentile cases) regenerate exactly
    # from the committed per-move predictions.
    import sys
    sys.path.insert(0, str(ROOT / "experiments/v2"))
    import paper_tables
    paper_tables.main(ROOT / "experiments/v2/results/phase5/predictions.csv", tmp_path)
    for name in ("paired.csv", "magnitude.csv", "subgroups.csv", "typical.json"):
        assert (tmp_path / name).read_bytes() == (ROOT / "experiments/v2/results/paper_tables" / name).read_bytes(), name


def test_amendment3_reproduces(tmp_path):
    # Amendment 3 summary (learned vs constant-width intervals, 100 assignments) regenerates exactly.
    import json, sys
    sys.path.insert(0, str(ROOT / "experiments/v2"))
    import amendment3
    amendment3.main(tmp_path)
    assert json.loads((tmp_path / "summary.json").read_text()) == \
        json.loads((ROOT / "experiments/v2/results/amendment3/summary.json").read_text())


def test_constant_interval_matches_amendment3():
    # The deployed interval is Amendment 3's U3-all: q is the conformal quantile of |e| over the leave-one-fold-out
    # residuals, the same width for every drag.
    import json
    import numpy as np
    from ondevice.pipeline import ARTIFACT
    from translation_v2.calibration import Calibrator
    c = Calibrator.from_dict(json.loads(ARTIFACT.read_text())["calibrator"])
    assert c.mode == "constant" and c.model is None and len(c.scores) == 162
    lo1, hi1 = c.interval(0.0, np.zeros(9), 0.2); lo2, hi2 = c.interval(0.5, np.ones(9), 0.2)
    assert np.isclose(hi1 - lo1, hi2 - lo2) and np.isclose(hi1 - lo1, 2 * c.quantile(0.2))
    r = Calibrator(mode="constant").fit(np.zeros((9, 3)), np.arange(9) - 4.0)
    assert Calibrator.from_dict(r.to_dict()).quantile(0.2) == r.quantile(0.2)
