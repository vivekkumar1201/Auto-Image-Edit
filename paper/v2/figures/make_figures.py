"""Generate every V2 manuscript figure from committed results (SVG + vector PDF + 300 dpi PNG).

    PYTHONPATH=. python paper/v2/figures/make_figures.py [--data DATA_ROOT] [--cache DEPTH_CACHE]

Figures 2 and 8 also need the ReS photos (--data) and the depth cache (--cache). The others read only CSV/JSON
under experiments/v2/results. Nothing is simulated: every mark is a measured value or a real image.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RES = REPO / "experiments/v2/results"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments/v2"))

# Palette: validated slots (dataviz reference palette, light mode) + context gray + text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"
PASTEL = dict(input="#eef2f7", geo="#dcebfb", hyp="#fde6d8", fuse="#d8f3ec", render="#f3e8fb", out="#fff4d6")

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})

ARM_LABEL = {"E0": "E0 fixed size", "E1": "E1 raw depth ratio", "E2": "E2 fitted depth (V1)",
             "E3": "E3 depth + drag (V1)", "E4": "E4 support plane", "E6": "E6 training mean",
             "E7": "E7 horizon (GeoCalib)", "E9": "E9 equal-weight fusion", "E10": "E10 adaptive fusion (a priori)",
             "E12": "E12 V2 (nested CV)"}
V2_ARMS = {"E4", "E7", "E9", "E10", "E12"}


def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def rows(p):
    return list(csv.DictReader(open(p)))


def boot_pairs(pairs, n=10000, seed=0):
    up = sorted(set(pairs)); idx = {p: np.flatnonzero(np.array(pairs) == p) for p in up}
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(n)]


# ------------------------------------------------------------------ Fig 1 architecture
def box(ax, x, y, w, h, text, color, dashed=False, size=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color,
                                ec=INK2 if not dashed else GRAY, lw=0.9, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK if not dashed else INK2,
            linespacing=1.25)


def arrow(ax, a, b, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK2 if not dashed else GRAY,
                                 ls="--" if dashed else "-", shrinkA=2, shrinkB=2))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 4.0)); ax.set_xlim(0, 16.0); ax.set_ylim(0, 8.2); ax.axis("off")
    G, HX, FX, OX = 2.45, 6.35, 10.25, 14.05          # column x positions
    gw, hw, fw, ow = 3.3, 3.3, 3.2, 1.9
    box(ax, 0.1, 3.4, 2.0, 1.4, "RGB photo $I$\nselection\ndrop point $q$", PASTEL["input"], size=6.2)
    geo = [(5.7, "Metric depth $\\hat Z$\nDepth Anything V2 S"), (3.5, "Mask $M$, contact $c$\nMobileSAM / annotated"),
           (1.3, "Gravity, focal length\nGeoCalib $\\to \\ell_\\infty$")]
    for y, t in geo:
        box(ax, G, y, gw, 1.1, t, PASTEL["geo"], size=6.2)
        arrow(ax, (2.1, 4.1), (G, y + 0.55))
    hyp = [(6.4, "H1  contact-depth ratio\n$\\log \\hat Z_c / \\hat Z_q$"),
           (5.0, "H2$_k$  support plane $k$\n$\\lambda_k^\\top\\tilde{q}\\,/\\,\\lambda_k^\\top\\tilde{c}$"),
           (3.6, "H3  horizon line\n$\\ell_\\infty^\\top\\tilde{q}\\,/\\,\\ell_\\infty^\\top\\tilde{c}$"),
           (2.2, "H23  plane + horizon\nfused line")]
    for y, t in hyp:
        box(ax, HX, y, hw, 1.0, t, PASTEL["hyp"], size=6.2)
        arrow(ax, (HX + hw, y + 0.5), (FX, min(max(y + 0.5, 3.3), 5.8)))
    box(ax, HX, 0.4, hw, 1.0, "E8 depth-layer\nreprojection (not impl.)", "#f7f7f7", dashed=True, size=6.2)
    links = [(5.7, 6.4), (5.7, 5.0), (3.5, 6.4), (3.5, 5.0), (3.5, 3.6), (1.3, 3.6), (1.3, 2.2)]
    for ya, yb in links:
        arrow(ax, (G + gw, ya + 0.55), (HX, yb + 0.5))
    arrow(ax, (G + gw, 6.25), (HX, 0.9), dashed=True)
    box(ax, FX, 3.0, fw, 3.1, "Reliability-aware\nfusion\n\nheteroscedastic $\\sigma_j(\\phi)$\ncompatibility clusters\nmixture + outlier\nconformal interval",
        PASTEL["fuse"], size=6.2)
    box(ax, FX, 0.4, fw, 1.6, "Stage D joint segm.\nStage E rendering\n(not in V2 eval.)", "#f7f7f7", dashed=True, size=6.2)
    box(ax, OX, 3.65, ow, 1.8, "$\\hat s=\\exp\\hat y$\n80 % interval\nchosen surface", PASTEL["out"], size=6.2)
    arrow(ax, (FX + fw, 4.55), (OX, 4.55)); arrow(ax, (FX + fw / 2, 3.0), (FX + fw / 2, 2.0), dashed=True)
    ax.text(0.1, 7.85, "Solid: implemented and evaluated.  Dashed: proposed, not implemented.  Networks are frozen; "
            "only the fusion stage is trained.", fontsize=6.5, color=INK2)
    save(fig, "fig1_architecture")


# ------------------------------------------------------------------ Fig 2 hypotheses on a real photo
def fig_hypotheses(data, cache, case="p38_1"):
    import cv2
    from data import destination, load_photo
    from scale_model import anchor
    from translation_v2.hypotheses import _samples, generate
    from geometry.support import ransac_planes
    with np.load(Path(cache) / f"{case}.npz") as z:
        depth, mask = z["depth"], z["annotation"]
    photo = load_photo(data, case)[..., ::-1]
    _, ext, _ = destination(data, case, depth.shape); q = anchor(ext); c = anchor(mask)
    hz = json.loads((RES / "geocalib_res.json").read_text())[case]
    hyps, _ = generate(depth, mask, q, rng=np.random.default_rng(zlib.crc32(case.encode())),
                       horizon=(np.array(hz["lam"]), np.array(hz["cov"])))
    h, w = depth.shape
    radius = max(4, round(0.045 * min(h, w)))
    u, v, zz = _samples(depth, mask, c, q, radius)
    planes = ransac_planes(u, v, zz, max(h, w), np.random.default_rng(zlib.crc32(case.encode())))
    rec = {r["case"]: r for r in json.loads((RES / "hypotheses_res_h3.json").read_text())}[case]
    pred = {r["case"]: r for r in rows(RES / "phase5/predictions.csv")}[case]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw=dict(wspace=0.06))
    axs[0].imshow(photo); axs[0].contour(mask > 0, levels=[0.5], colors=[BLUE], linewidths=1.0)
    for p, lab in ((c, "$c$"), (q, "$q$")):
        axs[0].plot(*p, "o", ms=5, mfc="white", mec=INK, mew=1); axs[0].text(p[0] + 6, p[1] - 4, lab, color="white", fontsize=9)
    lam = np.array(hz["lam"]); xs = np.array([0, w - 1])
    axs[0].plot(xs, -(lam[0] * xs + lam[2]) / lam[1], color=ORANGE, lw=1.2)
    axs[0].text(6, -(lam[0] * 6 + lam[2]) / lam[1] - 8, "GeoCalib horizon", color=INK, fontsize=6.5,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    axs[0].set_title("(a) selection, contact c, drop q", fontsize=8)
    im = axs[1].imshow(depth, cmap="Blues_r"); axs[1].set_title("(b) metric depth $\\hat Z$ (m)", fontsize=8)
    cb = fig.colorbar(im, ax=axs[1], fraction=0.035, pad=0.03); cb.ax.tick_params(labelsize=6, pad=1)
    axs[2].imshow(photo, alpha=0.45)
    marks = ["o", "s", "^"]
    for k, pl in enumerate(planes):
        s = pl.support
        axs[2].scatter(s[:, 0], s[:, 1], s=3, marker=marks[k % 3], color=[BLUE, AQUA, ORANGE][k % 3],
                       label=f"plane {k} ({len(s)} inliers)", linewidths=0)
    axs[2].legend(fontsize=6, loc="lower left", frameon=True, markerscale=2.5)
    axs[2].set_title("(c) RANSAC support planes", fontsize=8)
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
    lines = [f"{hh.name}{'' if hh.name != 'H2' else ' ' + hh.surface}: s={math.exp(hh.x):.2f}" for hh in hyps]
    txt = ("Hypotheses: " + ";  ".join(lines) + f".   V2 (E12) $\\hat s$ = {math.exp(float(pred['E12'])):.2f};  "
           f"annotated s = {math.exp(rec['label']['y']):.2f}.")
    fig.text(0.5, 0.02, txt, ha="center", fontsize=6.5, color=INK)
    save(fig, "fig2_hypotheses")


# ------------------------------------------------------------------ Fig 3 compression
def fig_compression():
    recs = json.loads((RES / "hypotheses_res_h3.json").read_text())
    y = np.array([r["label"]["y"] for r in recs]); x = np.array([next(h["x"] for h in r["hypotheses"] if h["name"] == "H1") for r in recs])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.axhline(0, color=GRID, lw=0.8, zorder=0); ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.scatter(y, x, s=14, color=BLUE, edgecolor="white", linewidth=0.5, zorder=2)
    lim = np.array([-1.6, 1.6]); ax.plot(lim, lim, color=GRAY, lw=1, ls="--"); ax.text(1.05, 1.25, "x = y", color=INK2, fontsize=7)
    b = np.polyfit(y, x, 1); ax.plot(lim, np.polyval(b, lim), color=ORANGE, lw=1.5)
    ax.text(0.55, -0.55, f"OLS x on y: slope {b[0]:.2f}", color=INK, fontsize=7)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("annotated log scale  y"); ax.set_ylabel("depth-ratio hypothesis  x = log $\\hat Z_c/\\hat Z_q$")
    ax.set_title(f"Depth-ratio compression (ReS, n = {len(y)})", fontsize=8)
    save(fig, "fig3_compression")


# ------------------------------------------------------------------ Fig 4 ablation with CIs
def fig_ablation():
    P = rows(RES / "phase5/predictions.csv")
    y = np.array([float(r["y"]) for r in P]); B = boot_pairs([r["pair"] for r in P])
    arms = ["E0", "E6", "E7", "E10", "E4", "E1", "E9", "E3", "E2", "E12"]
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    for i, a in enumerate(arms):
        e = np.abs(np.array([float(r[a]) for r in P]) - y); bs = [e[j].mean() for j in B]
        lo, hi = np.percentile(bs, [2.5, 97.5]); col = BLUE if a in V2_ARMS else GRAY
        ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(e.mean(), i, "o", ms=6, color=col, mec="white", mew=1)
        ax.text(hi + 0.006, i, f"{e.mean():.3f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels([ARM_LABEL[a] for a in arms], fontsize=7)
    ax.set_xlabel("mean |Δ log s|  (pair-bootstrap 95 % CI)"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(0.2, 0.45)
    ax.set_title("Protocol A, 162 moves, annotated masks\n(gray: baselines, blue: V2 components)", fontsize=7.5)
    save(fig, "fig4_ablation")


# ------------------------------------------------------------------ Fig 5 strata heatmap
def fig_strata():
    S = rows(RES / "phase5/strata.csv")
    strata = list(dict.fromkeys(r["stratum"] for r in S)); arms = ["E0", "E1", "E2", "E3", "E7", "E9", "E10", "E12"]
    M = np.array([[float(next(r for r in S if r["stratum"] == s and r["arm"] == a)["mean_abs_log"]) for a in arms] for s in strata])
    N = [next(r for r in S if r["stratum"] == s)["n"] for s in strata]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.8, aspect="auto")
    for i in range(M.shape[0]):
        best = M[i].argmin()
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.5 else INK, fontweight="bold" if j == best else "normal")
    ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, fontsize=7)
    ax.set_yticks(range(len(strata))); ax.set_yticklabels([f"{s.replace('_', ' ')} (n={n})" for s, n in zip(strata, N)], fontsize=7)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("mean |Δ log s|", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.set_title("Error by stratum (bold = lowest in row; descriptive, no CIs)", fontsize=8)
    save(fig, "fig5_strata")


# ------------------------------------------------------------------ Fig 6 calibration
def fig_calibration():
    s = json.loads((RES / "phase5_calibration/summary.json").read_text())
    rc = rows(RES / "phase5_calibration/risk_coverage.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.35))
    names = [("U0", "raw posterior sd"), ("U1", "variance model"), ("U2", "conformal")]
    for k, (nom, key) in enumerate(((0.8, "cov80"), (0.95, "cov95"))):
        for i, (u, lab) in enumerate(names):
            v = s[u][key]; xpos = k * 4 + i
            a.bar(xpos, v, width=0.8, color=[GRAY, BLUE, AQUA][i], label=lab if k == 0 else None)
            a.text(xpos, v - 0.04, f"{v:.2f}", ha="center", va="top", fontsize=6.5, color="white" if i else INK)
        a.plot([k * 4 - 0.5, k * 4 + 2.5], [nom, nom], color=INK, lw=1, ls="--")
        a.text(k * 4 + 2.6, nom, f"{int(nom * 100)} %", va="center", fontsize=6.5, color=INK)
    a.set_xticks([1, 5]); a.set_xticklabels(["80 % interval", "95 % interval"]); a.set_ylim(0, 1.0); a.set_xlim(-0.7, 7.4)
    a.set_ylabel("empirical coverage (dashed: nominal)")
    a.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    a.set_title("(a) interval coverage, E12, 162 moves", fontsize=8)
    for m, col, lab in (("U0", GRAY, "U0 raw sd"), ("U1", BLUE, "U1 variance model"), ("oracle", INK, "oracle order")):
        r = [x for x in rc if x["method"] == m]
        b.plot([float(x["coverage"]) for x in r], [float(x["risk"]) for x in r], color=col, lw=1.5 if m != "oracle" else 1,
               ls="-" if m != "oracle" else ":", label=lab)
    b.axhline(s["random_aurc"], color=GRID, lw=1); b.text(0.02, s["random_aurc"] + 0.01, "full-coverage error", fontsize=6.5, color=INK2)
    b.set_xlabel("coverage (fraction of moves answered)"); b.set_ylabel("mean |Δ log s| of answered moves")
    b.legend(fontsize=6.5, frameon=False, loc="lower right"); b.set_title("(b) risk–coverage", fontsize=8); b.set_ylim(0, 0.45)
    save(fig, "fig6_calibration")


# ------------------------------------------------------------------ Fig 7 seed robustness
def fig_seeds():
    sets = [("move name\n(Phase 5)", RES / "phase5"), ("drop point\n(app)", RES / "seed_robustness/drop")] + \
           [(f"fixed {k}", RES / f"seed_robustness/{k}") for k in (0, 1, 2)]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for i, (lab, d) in enumerate(sets):
        c = next(r for r in rows(d / "contrasts.csv") if r["kind"] == "primary")
        ax.plot([float(c["lo"]), float(c["hi"])], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(float(c["diff"]), i, "o", color=BLUE, mec="white", ms=6)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(sets))); ax.set_yticklabels([s[0] for s in sets], fontsize=6.5)
    ax.set_xlabel("E12 − E2, mean |Δ log s| (95 % CI)"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("Primary comparison under five RANSAC seed schemes", fontsize=8)
    save(fig, "fig7_seeds")


# ------------------------------------------------------------------ Fig 8 qualitative successes and failures
def fig_qualitative(data, cache):
    import cv2
    from data import destination, load_photo
    from scale_model import anchor
    P = {r["case"]: r for r in rows(RES / "phase5/predictions.csv")}
    err = {c: abs(float(r["E12"]) - float(r["y"])) for c, r in P.items()}
    big = [c for c, r in P.items() if abs(float(r["y"])) > math.log(1.2)]
    good = sorted(big, key=lambda c: (err[c], c))[:3]          # lowest E12 error among clear scale changes
    bad = sorted(P, key=lambda c: (-err[c], c))[:3]             # highest E12 error overall
    fig, axs = plt.subplots(2, 6, figsize=(7.2, 2.55), gridspec_kw=dict(wspace=0.03, hspace=0.3))
    for row, cases, tag in ((0, good, "lowest error (|s−1| > 20 %)"), (1, bad, "highest error")):
        for k, case in enumerate(cases):
            with np.load(Path(cache) / f"{case}.npz") as z:
                mask = z["annotation"]
            pair, d = case.split("_"); other = f"{pair}_{3 - int(d)}"
            src, dst = load_photo(data, case)[..., ::-1], load_photo(data, other)[..., ::-1]
            _, ext, _ = destination(data, case, mask.shape); q = anchor(ext)
            x, y0, w, h = cv2.boundingRect(mask)
            a0, a1 = axs[row, 2 * k], axs[row, 2 * k + 1]
            a0.imshow(src); a0.add_patch(Rectangle((x, y0), w, h, fill=False, ec="white", lw=1))
            a1.imshow(dst)
            tx, ty, tw, th = cv2.boundingRect(ext)
            a1.add_patch(Rectangle((tx, ty), tw, th, fill=False, ec="white", lw=1, ls="--"))
            for key, col in (("E2", GRAY), ("E12", ORANGE)):
                s_ = math.exp(float(P[case][key])); pw, ph = w * s_, h * s_
                a1.add_patch(Rectangle((q[0] - pw / 2, q[1] - ph), pw, ph, fill=False, ec=col, lw=1.2))
            a1.set_title(f"s {math.exp(float(P[case]['y'])):.2f} | E12 {math.exp(float(P[case]['E12'])):.2f}"
                         f" | E2 {math.exp(float(P[case]['E2'])):.2f}", fontsize=5.5, pad=2)
            a1.set_xlim(0, dst.shape[1]); a1.set_ylim(dst.shape[0], 0)
            a0.set_title(case, fontsize=6, pad=2)
            for a in (a0, a1):
                a.set_xticks([]); a.set_yticks([])
        axs[row, 0].set_ylabel(tag, fontsize=6.5)
    save(fig, "fig8_qualitative")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("/home/user/liyaojiang1998/pixelman/datasets/ReS"))
    ap.add_argument("--cache", type=Path, default=Path("/home/user/v2-cache"))
    a = ap.parse_args()
    fig_architecture(); fig_compression(); fig_ablation(); fig_strata(); fig_calibration(); fig_seeds()
    if a.data.exists() and a.cache.exists():
        fig_hypotheses(a.data, a.cache); fig_qualitative(a.data, a.cache)
    else:
        print("skipped figures 2 and 8 (ReS photos / depth cache not found)")
