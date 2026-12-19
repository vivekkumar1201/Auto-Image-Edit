"""Phase 5 evaluation on ReS, implementing docs/v2/PREREGISTRATION.md exactly.

Usage:
    PYTHONPATH=. python experiments/v2/phase5.py experiments/v2/results/hypotheses_res_h3.json \
        experiments/v2/results/phase5 [--cache /home/user/v2-cache]

Writes predictions.csv, summary.csv, strata.csv, contrasts.csv, protocol_b.csv, risk_coverage.csv,
selection.json, latency.json. Seeds: bootstrap 0. Annotated masks throughout.
"""
import argparse, csv, json, math, sys, time, zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from translation_v2.estimator import Config, Estimator
from translation_v2.hypotheses import Hypothesis

L05 = math.log(1.05)
ALL = ("H1", "H2", "H3", "H23")
CANDIDATES = {
    "c1_H1H2_nogain": Config(types=("H1", "H2"), calibrate_gain=False),
    "c2_all_nogain": Config(types=ALL, calibrate_gain=False),
    "c3_all_nogain_gate": Config(types=ALL, calibrate_gain=False, gate_h3=True, gate_dev=0.2),
    "c4_all_inversion": Config(types=ALL),
    "c5_all_shrunk_gate": Config(types=ALL, gain_prior_sd=0.25, gate_h3=True, gate_dev=0.2),
    "c6_H1_inversion": Config(types=("H1",)),
}
E10 = "c5_all_shrunk_gate"
NOT_RUN = {"E8": "depth-layer reprojection not implemented", "E11": "joint segmentation (Stage D) not implemented"}


# ---------------------------------------------------------------- data
def load(path):
    out = []
    for r in json.loads(Path(path).read_text()):
        out.append(dict(case=r["case"], pair=r["pair"], fold=r["fold"], amodal=r["amodal"], ctx=r["context"],
                        hyps=[Hypothesis(**h) for h in r["hypotheses"]], y=r["label"]["y"]))
    return out


def released():
    v1 = {}
    for r in csv.DictReader(open(REPO / "experiments/scale/results/moves.csv")):
        if r["mask"] == "annotation" and r["method"] in ("fixed", "symmetric", "depth_fit", "combined"):
            v1[(r["case"], r["method"])] = math.log(float(r["scale"]))
    for r in csv.DictReader(open(REPO / "experiments/translation/results/foreground.csv")):
        if r["selection"] == "annotated" and r["method"] in ("conditioned", "median_growth"):
            v1[(r["case"], r["method"])] = math.log(float(r["scale"]))
    return v1


def first(r, name, pred=lambda h: True):
    return next((h.x for h in r["hyps"] if h.name == name and pred(h)), None)


# ---------------------------------------------------------------- arms
def fit_predict(cfg, train, test):
    est = Estimator(cfg).fit([(r["hyps"], r["ctx"], r["y"]) for r in train])
    return {r["case"]: est.predict(r["hyps"], r["ctx"]) for r in test}


def mean_abs(cfg, train, test):
    p = fit_predict(cfg, train, test)
    return float(np.mean([abs(p[r["case"]].log_scale - r["y"]) for r in test]))


def select(train):
    """Inner leave-one-fold-out over the training folds; returns (choice, scores)."""
    folds = sorted({r["fold"] for r in train})
    scores = {}
    for name, cfg in CANDIDATES.items():
        errs, n = 0.0, 0
        for k in folds:
            inner_tr = [r for r in train if r["fold"] != k]; inner_te = [r for r in train if r["fold"] == k]
            errs += mean_abs(cfg, inner_tr, inner_te) * len(inner_te); n += len(inner_te)
        scores[name] = errs / n
    return min(scores, key=lambda k: (scores[k], list(CANDIDATES).index(k))), scores


def run(records, v1):
    rows, selection = [], {}
    for k in range(5):
        train = [r for r in records if r["fold"] != k]; test = [r for r in records if r["fold"] == k]
        choice, scores = select(train)
        selection[k] = dict(choice=choice, inner_scores=scores)
        e10 = fit_predict(CANDIDATES[E10], train, test)
        e12 = fit_predict(CANDIDATES[choice], train, test)
        m = float(np.mean([r["y"] for r in train]))
        for r in test:
            c, h1 = r["case"], first(r, "H1")
            e4 = first(r, "H2", lambda h: h.features.get("same_plane") == 1.0)
            e7 = first(r, "H3")
            raw = [h.x for h in r["hyps"] if h.name in ALL]
            row = dict(case=c, pair=r["pair"], fold=k, y=r["y"],
                       E0=v1[(c, "fixed")], E1=v1[(c, "symmetric")], E2=v1[(c, "depth_fit")], E3=v1[(c, "combined")],
                       E4=e4 if e4 is not None else h1, E6=m, E7=e7 if e7 is not None else h1,
                       E9=float(np.mean(raw)),
                       E10=e10[c].log_scale, E10_sd=e10[c].sd, E12=e12[c].log_scale, E12_sd=e12[c].sd,
                       E12_config=choice, E5_B=v1[(c, "conditioned")], E6_B=v1[(c, "median_growth")],
                       amodal=int(r["amodal"]), planes=sum(h.name == "H2" for h in r["hyps"]),
                       truncated=int(r["ctx"]["truncated"] > 0), has_h3=int(e7 is not None), has_plane=int(e4 is not None))
            rows.append(row)
    return rows, selection


ARMS_A = ["E0", "E1", "E2", "E3", "E4", "E6", "E7", "E9", "E10", "E12"]


# ---------------------------------------------------------------- metrics
def metrics(pred, y, sd=None):
    e = pred - y
    ape = 100 * np.abs(np.expm1(e))
    d = np.abs(y) >= L05
    out = dict(n=len(e), mean_abs_log=float(np.mean(np.abs(e))), MAPE=float(ape.mean()), MdAPE=float(np.median(ape)),
               hit5=float(np.mean(ape <= 5 + 1e-9)), hit10=float(np.mean(ape <= 10 + 1e-9)),
               hit20=float(np.mean(ape <= 20 + 1e-9)),
               direction=float(np.mean(np.sign(pred[d]) == np.sign(y[d]))) if d.any() else float("nan"))
    if sd is not None:
        z = np.abs(e) / sd
        out.update(cov80=float(np.mean(z <= 1.2816)), cov95=float(np.mean(z <= 1.96)),
                   nll=float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2)),
                   aurc=float(np.mean(risk_coverage(np.abs(e), sd)[:, 1])))
    return out


def risk_coverage(err, sd):
    order = np.argsort(sd, kind="stable")
    cum = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    return np.column_stack((np.arange(1, len(err) + 1) / len(err), cum))


def boot_index(pairs, n=10000, seed=0):
    up = sorted(set(pairs)); idx = {p: np.flatnonzero(np.array(pairs) == p) for p in up}
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(n)]


def contrast(a, b, y, B):
    d = np.abs(a - y) - np.abs(b - y)
    bs = np.array([d[i].mean() for i in B])
    p = min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(p))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run_max
    return adj


STRATA = {
    "all": lambda r: True,
    "toward_camera": lambda r: r["y"] >= L05,
    "away": lambda r: r["y"] <= -L05,
    "constant_depth": lambda r: abs(r["y"]) < L05,
    "moderate_enlarge": lambda r: L05 <= r["y"] <= math.log(1.5),
    "large_enlarge": lambda r: r["y"] > math.log(1.5),
    "occluded_destination": lambda r: r["amodal"] == 1,
    "multiple_surfaces": lambda r: r["planes"] >= 2,
    "truncated_source": lambda r: r["truncated"] == 1,
}


# ---------------------------------------------------------------- latency
def latency(cache, records):
    from data import destination
    from scale_model import anchor
    from translation_v2.hypotheses import generate
    hz = json.loads((REPO / "experiments/v2/results/geocalib_res.json").read_text())
    est = Estimator(CANDIDATES[E10]).fit([(r["hyps"], r["ctx"], r["y"]) for r in records])
    tg, tp = [], []
    root = Path("/home/user/liyaojiang1998/pixelman/datasets/ReS")
    for r in records:
        with np.load(Path(cache) / (r["case"] + ".npz")) as z:
            depth, mask = z["depth"], z["annotation"]
        _, extent, _ = destination(root, r["case"], depth.shape)
        q = anchor(extent); h = hz[r["case"]]
        t = time.perf_counter()
        hyps, ctx = generate(depth, mask, q, rng=np.random.default_rng(zlib.crc32(r["case"].encode())),
                             horizon=(np.array(h["lam"]), np.array(h["cov"])))
        tg.append(time.perf_counter() - t)
        t = time.perf_counter(); est.predict(hyps, ctx); tp.append(time.perf_counter() - t)
    import platform
    return dict(machine=platform.processor() or platform.machine(), cpu_note="cloud Linux container, not Apple Silicon",
                generate_ms_median=1e3 * float(np.median(tg)), generate_ms_p95=1e3 * float(np.percentile(tg, 95)),
                fuse_ms_median=1e3 * float(np.median(tp)), fuse_ms_p95=1e3 * float(np.percentile(tp, 95)),
                excluded="depth network, GeoCalib and segmentation inference")


# ---------------------------------------------------------------- main
def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main(hyp_path, out, cache=None):
    out.mkdir(parents=True, exist_ok=True)
    records = load(hyp_path)
    rows, selection = run(records, released())
    write(out / "predictions.csv", rows)
    (out / "selection.json").write_text(json.dumps(selection, indent=1))
    y = np.array([r["y"] for r in rows]); pairs = [r["pair"] for r in rows]
    col = lambda a, rs=rows: np.array([r[a] for r in rs], float)

    summary = []
    for a in ARMS_A:
        sd = col(a + "_sd") if a in ("E10", "E12") else None
        summary.append(dict(protocol="A", arm=a, **metrics(col(a), y, sd)))
    for a, why in NOT_RUN.items():
        summary.append(dict(protocol="A", arm=a, n=0, note="not run: " + why))
    keys = list(dict.fromkeys(k for s in summary for k in s))
    write(out / "summary.csv", [{k: s.get(k, "") for k in keys} for s in summary])

    B = boot_index(pairs)
    spec = [("primary", "E12", "E2"), ("secondary", "E10", "E9"), ("secondary", "E12", "E1"),
            ("secondary", "E12", "E3"), ("secondary", "E7", "E1")]
    cons = [dict(kind=k, a=a, b=b, **contrast(col(a), col(b), y, B)) for k, a, b in spec]
    adj = holm(np.array([c["p"] for c in cons[1:]]))
    for c, p in zip(cons[1:], adj):
        c["p_holm"] = float(p)
    cons[0]["p_holm"] = cons[0]["p"]
    write(out / "contrasts.csv", cons)

    strata = []
    for s, f in STRATA.items():
        sel = [r for r in rows if f(r)]
        if not sel:
            continue
        ys = col("y", sel)
        for a in ARMS_A:
            strata.append(dict(stratum=s, arm=a, **{k: v for k, v in metrics(col(a, sel), ys).items()}))
    write(out / "strata.csv", strata)

    fg = [r for r in rows if r["y"] > math.log(1.1)]
    ys, Bf = col("y", fg), boot_index([r["pair"] for r in fg])
    pb = [dict(protocol="B", arm=a, **metrics(col(a, fg), ys)) for a in ("E0", "E1", "E2", "E3", "E5_B", "E6_B", "E10", "E12")]
    for c in [("E12", "E2"), ("E5_B", "E2"), ("E6_B", "E2"), ("E12", "E6_B")]:
        pb.append(dict(protocol="B_contrast", arm=f"{c[0]}-{c[1]}", n=len(fg), **contrast(col(c[0], fg), col(c[1], fg), ys, Bf)))
    keys = list(dict.fromkeys(k for r in pb for k in r))
    write(out / "protocol_b.csv", [{k: r.get(k, "") for k in keys} for r in pb])

    rc = []
    for a in ("E10", "E12"):
        for cov, risk in risk_coverage(np.abs(col(a) - y), col(a + "_sd")):
            rc.append(dict(arm=a, coverage=cov, risk=risk))
    write(out / "risk_coverage.csv", rc)
    if cache:
        (out / "latency.json").write_text(json.dumps(latency(cache, records), indent=1))
    for s in summary:
        if s.get("n"):
            print(f"{s['arm']:4} mean|e| {s['mean_abs_log']:.4f} MdAPE {s['MdAPE']:6.2f} hit10 {s['hit10']:.3f}"
                  + (f" cov95 {s['cov95']:.2f}" if "cov95" in s else ""))
    for c in cons:
        print(f"{c['kind']:9} {c['a']}-{c['b']}: {c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] p_holm {c['p_holm']:.3f}")
    print("selected:", {k: v["choice"] for k, v in selection.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hypotheses", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--cache", type=Path)
    a = ap.parse_args(); main(a.hypotheses, a.out, a.cache)
