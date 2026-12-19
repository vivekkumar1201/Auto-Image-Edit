"""Phase 1 audit: independently recompute the 58-move foreground table from released rows.

Reads only checked-in CSVs (no models). APE = 100|s*w_src - w_tgt|/w_tgt with annotated widths.
Intervals: 10,000 bootstrap resamples of ReS *pairs* (cluster bootstrap), seed 0.
"""
import csv, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
out.mkdir(parents=True, exist_ok=True)

def rows(p):
    with open(repo / p) as f:
        return list(csv.DictReader(f))

moves = rows("experiments/scale/results/moves.csv")
fg = rows("experiments/translation/results/foreground.csv")

# Ground-truth width ratio from annotated widths, independent of any predicted mask.
truth = {}
for r in moves:
    if r["mask"] == "annotation" and r["method"] == "fixed":
        truth[r["case"]] = (int(r["true_source_width"]), int(r["target_width"]), r["pair"])
ratio = {c: t / s for c, (s, t, _) in truth.items()}

# Defect 3 check: does the released grouping ratio equal the annotated ratio for every selection?
mismatch = defaultdict(int)
for r in fg:
    if r["method"] == "fixed" and not math.isclose(float(r["width_ratio"]), ratio[r["case"]], rel_tol=1e-9):
        mismatch[r["selection"]] += 1

grow = sorted(c for c, v in ratio.items() if v > 1.1)
scale = {}
for r in moves:
    if r["mask"] == "annotation" and r["method"] in ("fixed", "cursor_or_fixed", "symmetric", "depth_fit", "combined"):
        scale[(r["case"], {"symmetric": "raw_depth_ratio", "cursor_or_fixed": "cursor_depth_fixed_fallback", "depth_fit": "fitted_depth",
                           "combined": "depth_plus_drag"}.get(r["method"], r["method"]))] = float(r["scale"])
for r in fg:
    if r["selection"] == "annotated" and r["method"] in ("conditioned", "median_growth"):
        scale[(r["case"], {"conditioned": "foreground_conditioned",
                           "median_growth": "growth_prior"}[r["method"]])] = float(r["scale"])

methods = ["fixed", "raw_depth_ratio", "cursor_depth_fixed_fallback", "fitted_depth", "depth_plus_drag",
           "foreground_conditioned", "growth_prior"]
pairs = sorted({truth[c][2] for c in grow})
by_pair = {p: [i for i, c in enumerate(grow) if truth[c][2] == p] for p in pairs}
rng = np.random.default_rng(0)
boot = [np.concatenate([by_pair[p] for p in rng.choice(pairs, len(pairs))]) for _ in range(10000)]

def errs(m):
    s, t = np.array([truth[c][0] for c in grow]), np.array([truth[c][1] for c in grow])
    k = np.array([scale[(c, m)] for c in grow])
    return 100 * np.abs(k * s - t) / t, np.abs(np.log(k * s / t))

table, ape_of = [], {}
for m in methods:
    ape, lg = errs(m)
    ape_of[m] = ape
    bm = [ape[b].mean() for b in boot]; bd = [np.median(ape[b]) for b in boot]
    table.append(dict(method=m, n=len(ape), median_ape=np.median(ape), mean_ape=ape.mean(),
                      within_5=int((ape < 5).sum()), within_10=int((ape < 10).sum()),
                      within_20=int((ape < 20).sum()), abs_log=lg.mean(),
                      mean_ci=list(np.percentile(bm, [2.5, 97.5])),
                      median_ci=list(np.percentile(bd, [2.5, 97.5]))))

# Strata by required enlargement, using annotated ratio only.
strata = {"1.1-1.5": lambda v: v <= 1.5, ">1.5": lambda v: v > 1.5}
strat = []
for name, f in strata.items():
    idx = np.array([f(ratio[c]) for c in grow])
    for m in methods:
        strat.append(dict(stratum=name, n=int(idx.sum()), method=m,
                          median_ape=float(np.median(ape_of[m][idx])), mean_ape=float(ape_of[m][idx].mean())))

# Paired contrast: growth prior vs conditioned solver (pair bootstrap of mean APE difference).
d = ape_of["foreground_conditioned"] - ape_of["growth_prior"]
contrast = dict(mean_diff=float(d.mean()), ci=list(np.percentile([d[b].mean() for b in boot], [2.5, 97.5])))

res = dict(n_grow=len(grow), n_pairs=len(pairs), n_over_1p5=int(sum(ratio[c] > 1.5 for c in grow)),
           grouping_mismatches_vs_annotated=dict(mismatch), table=table, strata=strat,
           conditioned_minus_prior=contrast)
(out / "foreground_audit.json").write_text(json.dumps(res, indent=1, default=float))
print(f"grow n={len(grow)} pairs={len(pairs)} >1.5x={res['n_over_1p5']} grouping mismatches={dict(mismatch)}")
print(f"{'method':24}{'med':>7}{'mean':>7}{'<10%':>6}{'<20%':>6}  mean 95% CI       median 95% CI")
for t in table:
    print(f"{t['method']:24}{t['median_ape']:7.2f}{t['mean_ape']:7.2f}{t['within_10']:6}{t['within_20']:6}"
          f"  [{t['mean_ci'][0]:5.2f},{t['mean_ci'][1]:5.2f}]   [{t['median_ci'][0]:5.2f},{t['median_ci'][1]:5.2f}]")
for s in strat:
    print(f"  {s['stratum']:8} n={s['n']:2} {s['method']:24} med {s['median_ape']:6.2f} mean {s['mean_ape']:6.2f}")
print("conditioned - prior mean APE:", contrast)
