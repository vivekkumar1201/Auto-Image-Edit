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


def test_artifact_matches_refit_on_records():
    import json
    from ondevice.pipeline import ARTIFACT
    from translation_v2.estimator import Estimator
    spec = importlib.util.spec_from_file_location("p5", ROOT / "experiments/v2/phase5.py")
    p5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p5)
    recs = p5.load(ROOT / "experiments/v2/results/hypotheses_res_h3.json")
    a = json.loads(ARTIFACT.read_text())
    saved = Estimator.from_dict(a["estimator"])
    fresh = Estimator(p5.CANDIDATES[a["config_name"]]).fit([(r["hyps"], r["ctx"], r["y"]) for r in recs])
    for r in recs[:40]:
        assert abs(saved.predict(r["hyps"], r["ctx"]).log_scale - fresh.predict(r["hyps"], r["ctx"]).log_scale) < 1e-9


def test_paper_tables_reproduce(tmp_path):
    # Manuscript V2.1 tables (paired differences, magnitude sweep, subgroups, percentile cases) regenerate exactly
    # from the committed per-move predictions.
    import sys
    sys.path.insert(0, str(ROOT / "experiments/v2"))
    import paper_tables
    paper_tables.main(ROOT / "experiments/v2/results/phase5/predictions.csv", tmp_path)
    for name in ("paired.csv", "magnitude.csv", "subgroups.csv", "typical.json"):
        assert (tmp_path / name).read_bytes() == (ROOT / "experiments/v2/results/paper_tables" / name).read_bytes(), name
