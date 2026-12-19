"""Phase 3 check: does depth-ratio log-error grow with drag length (correlation-decay prediction)?

Recovers dv/H per move from the vertical-only fit (log s = b * dv/H, per-fold b in weights.json).
Annotated masks, all 162 moves. Writes results/heteroscedasticity.json.
"""
import csv, json, math
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[2]
W = json.load(open(repo / "experiments/scale/results/weights.json"))
rows = [r for r in csv.DictReader(open(repo / "experiments/scale/results/moves.csv")) if r["mask"] == "annotation"]
by = {}
for r in rows:
    by.setdefault(r["case"], {})[r["method"]] = r
cases = sorted(by)
y = np.array([math.log(int(by[c]["fixed"]["target_width"]) / int(by[c]["fixed"]["true_source_width"])) for c in cases])
x = np.array([math.log(float(by[c]["symmetric"]["scale"])) for c in cases])
dv = np.array([math.log(float(by[c]["vertical_fit"]["scale"])) / W[by[c]["fixed"]["fold"]]["vertical_fit"][1] for c in cases])
pair = np.array([by[c]["fixed"]["pair"] for c in cases])
eps = x - y
rng = np.random.default_rng(0)
upairs = np.unique(pair)
idx = {p: np.where(pair == p)[0] for p in upairs}

def boot(stat, n=10000):
    v = [stat(np.concatenate([idx[p] for p in rng.choice(upairs, len(upairs))])) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

d = np.abs(dv)
res = dict(n=len(cases),
           spearman_abs_err_vs_abs_dv=spearman(np.abs(eps), d),
           ci=boot(lambda i: spearman(np.abs(eps[i]), d[i])),
           spearman_abs_err_vs_abs_true_logscale=spearman(np.abs(eps), np.abs(y)),
           ols_slope_y_on_x_through_origin=float((x @ y) / (x @ x)),
           var_y=float(y.var()), var_eps=float(eps.var()), cov_y_eps=float(np.cov(y, eps)[0, 1]))
q = np.quantile(d, [0, 1/3, 2/3, 1])
res["terciles"] = []
for lo, hi in zip(q[:-1], q[1:]):
    m = (d >= lo) & (d <= hi)
    xm, ym = x[m], y[m]
    res["terciles"].append(dict(abs_dv=[float(lo), float(hi)], n=int(m.sum()),
        rms_log_err=float(np.sqrt(np.mean(eps[m] ** 2))), sd_true_log=float(ym.std()),
        best_slope_through_origin=float((xm @ ym) / (xm @ xm))))
(repo / "experiments/audit_v2/results/heteroscedasticity.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

# Compression model: x = beta*y + eta.  beta = 1 + Cov(y,eps)/Var(y) = Cov(x,y)/Var(y).
def beta_of(i):
    return float(np.cov(x[i], y[i])[0, 1] / y[i].var(ddof=1))
allidx = np.arange(len(x))
beta = beta_of(allidx)
s2eta = float(np.var(x - beta * y, ddof=1))
comp = dict(beta=beta, beta_ci=boot(beta_of), sigma_eta2=s2eta,
            note="Posterior-mean slope under y|d ~ N(0,tau2(d)), x|y ~ N(beta*y, s2eta): k = beta*tau2/(beta^2*tau2 + s2eta)")
comp["terciles"] = []
for t in res["terciles"]:
    tau2 = t["sd_true_log"] ** 2
    comp["terciles"].append(dict(abs_dv=t["abs_dv"], predicted_slope=beta * tau2 / (beta ** 2 * tau2 + s2eta),
                                 observed_slope=t["best_slope_through_origin"]))
res["compression"] = comp
(repo / "experiments/audit_v2/results/heteroscedasticity.json").write_text(json.dumps(res, indent=1))
print(json.dumps(comp, indent=1))
