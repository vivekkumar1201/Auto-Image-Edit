"""Amendment 2 (post hoc, exploratory): rerun the Phase 5 protocol under the corrections of docs/v2/PREREGISTRATION.md.

Variants: registered (check: must reproduce results/phase5 exactly), A2.1 (H23 gate features), A2.2 (identity and
continuity, d0 = 0.05), both. For each: nested selection over c1-c6, mean |e|, E12 - E2 and E12(variant) -
E12(registered) with the pair-cluster bootstrap (10,000, seed 0), configurations chosen, H23 counts. Then
Amendment 1's calibration under A2.3 (pair-split), and the identity (q = c) and one-pixel continuity tests with the
deployed estimator (studio_assets/v2_estimator.json) and, for comparison, the registered one.

PYTHONPATH=. python experiments/v2/amendment2.py experiments/v2/results/amendment2 --cache /home/user/v2-cache
"""
import argparse, csv, json, sys, zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase5
from phase5 import CANDIDATES, boot_index, contrast, load, released, risk_coverage, run
from fit_artifact import amended
from calibrate_uncertainty import predict
from translation_v2.calibration import Calibrator
from translation_v2.estimator import Estimator, gated
from translation_v2.hypotheses import generate

RES = REPO / "experiments/v2/results"
VARIANTS = {
    "registered": ("hypotheses_res_h3.json", False),
    "A2.1": ("hypotheses_res_h3_a2.json", False),
    "A2.2": ("hypotheses_res_h3.json", True),
    "both": ("hypotheses_res_h3_a2.json", True),
}


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def with_candidates(cands, fn, *a):
    phase5.CANDIDATES = cands
    try:
        return fn(*a)
    finally:
        phase5.CANDIDATES = CANDIDATES


def h23_counts(records, cands, selection):
    gen = sum(h.name == "H23" for r in records for h in r["hyps"])
    gate = cands["c3_all_nogain_gate"]
    passing = sum(h.name == "H23" and gated(h, gate) for r in records for h in r["hyps"])
    used, model_folds = 0, 0
    for k in range(5):
        cfg = cands[selection[k]["choice"]]
        train = [r for r in records if r["fold"] != k]; test = [r for r in records if r["fold"] == k]
        est = Estimator(cfg).fit([(r["hyps"], r["ctx"], r["y"]) for r in train])
        model_folds += "H23" in est.models
        used += sum(o.name == "H23" for r in test for o in est.observations(r["hyps"], r["ctx"]))
    return dict(h23_generated=gen, h23_pass_gate=passing, h23_in_selected_observations=used,
                folds_with_h23_model=model_folds)


def calibration(records, cfgs, split):
    """Amendment 1's procedure (inner out-of-fold residuals per outer training set); split = A2.3."""
    rows = []
    for k in range(5):
        cfg = cfgs[k]
        train = [r for r in records if r["fold"] != k]; test = [r for r in records if r["fold"] == k]
        cal = []
        for j in sorted({r["fold"] for r in train}):
            cal += predict(cfg, [r for r in train if r["fold"] != j], [r for r in train if r["fold"] == j])
        c = Calibrator().fit([p["phi"] for p in cal], [p["y_hat"] - p["y"] for p in cal],
                             groups=[p["pair"] for p in cal] if split else None)
        for p in predict(cfg, train, test):
            s1 = float(c.sd(p["phi"])[0]); e = p["y_hat"] - p["y"]
            rows.append(dict(e=e, sd1=s1, in80=abs(e) <= c.quantile(0.2) * s1, in95=abs(e) <= c.quantile(0.05) * s1,
                             w80=2 * c.quantile(0.2) * s1, w95=2 * c.quantile(0.05) * s1, n_scores=len(c.scores)))
    ae = np.abs([r["e"] for r in rows]); s1 = np.array([r["sd1"] for r in rows])
    return dict(n=len(rows), cov80=float(np.mean([r["in80"] for r in rows])), cov95=float(np.mean([r["in95"] for r in rows])),
                width80=float(np.mean([r["w80"] for r in rows])), width95=float(np.mean([r["w95"] for r in rows])),
                aurc_U1=float(np.mean(risk_coverage(ae, s1)[:, 1])), mean_abs=float(ae.mean()),
                conformal_scores_per_fold=sorted({r["n_scores"] for r in rows}))


def identity_tests(cache, artifact):
    from scale_model import anchor
    a = json.loads(Path(artifact).read_text())
    est = Estimator.from_dict(a["estimator"])
    hz = json.loads((RES / "geocalib_res.json").read_text())
    ident, one, one_same, other = [], [], [], 0
    for f in sorted(Path(cache).glob("*.npz")):
        with np.load(f) as z:
            depth, mask = z["depth"], z["annotation"]
        h = hz[f.stem]; horizon = (np.array(h["lam"]), np.array(h["cov"]))
        c = anchor(mask); H, W = depth.shape
        for step, sink in (((0, 0), ident), ((1, 0), one), ((-1, 0), one), ((0, 1), one), ((0, -1), one)):
            q = (min(max(c[0] + step[0], 0), W - 1), min(max(c[1] + step[1], 0), H - 1))
            hyps, ctx = generate(depth, mask, q, rng=np.random.default_rng(zlib.crc32(f.stem.encode())), horizon=horizon)
            sink.append(float(np.exp(est.predict(hyps, ctx).log_scale)))
            if step != (0, 0):   # attribution: drop H2 hypotheses on a surface other than the source's
                same = [x for x in hyps if not (x.name == "H2" and x.features.get("same_plane") == 0.0)]
                one_same.append(float(np.exp(est.predict(same, ctx).log_scale)))
                other += any(x.name == "H2" and x.features.get("same_plane") == 0.0 and abs(x.x) > 0.1 for x in hyps)
    ident, one, one_same = np.array(ident), np.array(one), np.array(one_same)
    dev = lambda s: np.abs(s - 1)
    return dict(artifact=str(Path(artifact).relative_to(REPO)), config=a["config_name"],
                identity_d0=a["estimator"]["config"].get("identity_d0"),
                identity=dict(n=len(ident), changed_over_1pct=int(np.sum(dev(ident) > 0.01)),
                              max_abs_dev=float(dev(ident).max()), min=float(ident.min()), max=float(ident.max())),
                one_pixel=dict(n=len(one), changed_over_1pct=int(np.sum(dev(one) > 0.01)),
                               max_abs_dev=float(dev(one).max()), median_abs_dev=float(np.median(dev(one))),
                               over_5pct=int(np.sum(dev(one) > 0.05)), min=float(one.min()), max=float(one.max()),
                               drags_with_other_surface_H2_abs_x_over_0_1=int(other)),
                one_pixel_without_other_surface_H2=dict(
                    n=len(one_same), changed_over_1pct=int(np.sum(dev(one_same) > 0.01)),
                    over_5pct=int(np.sum(dev(one_same) > 0.05)), max_abs_dev=float(dev(one_same).max()),
                    median_abs_dev=float(np.median(dev(one_same))),
                    note="diagnostic only; the deployed estimator uses all hypotheses"))


def decomposition(records):
    """Mean squared H1 error = compression (slope) + mean bias^2 + residual variance (exact for the OLS fit of x on y)."""
    pts = np.array([(r["y"], next(h.x for h in r["hyps"] if h.name == "H1")) for r in records])
    y, x = pts[:, 0], pts[:, 1]; e = x - y
    beta = float(np.cov(x, y, bias=True)[0, 1] / np.var(y)); a = float(x.mean() - beta * y.mean())
    slope, bias, resid = (beta - 1) ** 2 * np.var(y), e.mean() ** 2, np.var(x - a - beta * y)
    tot = float(np.mean(e ** 2))
    return dict(n=len(y), beta=beta, mse=tot, share_compression=float(slope / tot), share_bias=float(bias / tot),
                share_residual=float(resid / tot))


def main(out, cache):
    out.mkdir(parents=True, exist_ok=True)
    v1 = released()
    reg = {r["case"]: r for r in csv.DictReader(open(RES / "phase5/predictions.csv"))}
    summary, contrasts, preds, cal, sels = [], [], [], [], {}
    for name, (hyp, a22) in VARIANTS.items():
        records = load(RES / hyp)
        cands = amended(CANDIDATES) if a22 else CANDIDATES
        rows, selection = with_candidates(cands, run, records, v1)
        sels[name] = selection
        y = np.array([r["y"] for r in rows]); B = boot_index([r["pair"] for r in rows])
        col = lambda a: np.array([r[a] for r in rows], float)
        e12_reg = np.array([float(reg[r["case"]]["E12"]) for r in rows])
        max_diff_reg = float(np.max(np.abs(col("E12") - e12_reg)))
        for r in rows:
            preds.append(dict(variant=name, case=r["case"], pair=r["pair"], fold=r["fold"], y=r["y"], E2=r["E2"],
                              E12=r["E12"], E12_sd=r["E12_sd"], E12_config=r["E12_config"], E12_registered=reg[r["case"]]["E12"]))
        summary.append(dict(variant=name, hypotheses=hyp, identity_d0=0.05 if a22 else "",
                            E12_mean_abs=float(np.mean(np.abs(col("E12") - y))), E2_mean_abs=float(np.mean(np.abs(col("E2") - y))),
                            E10_mean_abs=float(np.mean(np.abs(col("E10") - y))),
                            chosen=";".join(selection[k]["choice"] for k in range(5)),
                            max_abs_E12_change_vs_registered=max_diff_reg,
                            moves_E12_changed=int(np.sum(np.abs(col("E12") - e12_reg) > 1e-12)),
                            **h23_counts(records, cands, selection)))
        for a, b, bv in (("E12", "E2", col("E2")), ("E12", "E12_registered", e12_reg), ("E10", "E9", col("E9"))):
            contrasts.append(dict(variant=name, a=a, b=b, **contrast(col(a), bv, y, B)))
        cfgs = {k: cands[selection[k]["choice"]] for k in range(5)}
        for split in (False, True):
            cal.append(dict(variant=name, split_A2_3=split, **calibration(records, cfgs, split)))
        print(f"{name:10} E12 {summary[-1]['E12_mean_abs']:.4f} chosen {summary[-1]['chosen']} "
              f"H23 gen/pass/used {summary[-1]['h23_generated']}/{summary[-1]['h23_pass_gate']}/"
              f"{summary[-1]['h23_in_selected_observations']}  vs reg max {max_diff_reg:.2e}")
    assert summary[0]["max_abs_E12_change_vs_registered"] < 1e-9, "registered rerun must reproduce results/phase5"
    write(out / "summary.csv", summary); write(out / "contrasts.csv", contrasts); write(out / "predictions.csv", preds)
    for c in cal:
        c["conformal_scores_per_fold"] = "/".join(map(str, c["conformal_scores_per_fold"]))
    write(out / "calibration.csv", cal)
    (out / "selection.json").write_text(json.dumps(sels, indent=1))
    dec = decomposition(load(RES / "hypotheses_res_h3.json"))
    (out / "decomposition.json").write_text(json.dumps(dec, indent=1)); print("decomposition", dec)
    if cache:
        tests = [identity_tests(cache, REPO / "studio_assets/v2_estimator.json"),
                 identity_tests(cache, RES / "v2_estimator_registered.json")]
        (out / "identity.json").write_text(json.dumps(tests, indent=1))
        for t in tests:
            print(t["artifact"], "identity", t["identity"], "one-pixel", t["one_pixel"],
                  "same-surface", t["one_pixel_without_other_surface_H2"])
    for c in contrasts:
        print(f"{c['variant']:10} {c['a']}-{c['b']}: {c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]")
    for c in cal:
        print(c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path); ap.add_argument("--cache", type=Path)
    a = ap.parse_args(); main(a.out, a.cache)
