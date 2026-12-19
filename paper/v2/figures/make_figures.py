"""Generate every V2 manuscript figure from committed results (SVG + vector PDF + 300 dpi PNG).

    PYTHONPATH=. python paper/v2/figures/make_figures.py [--data DATA_ROOT] [--cache DEPTH_CACHE]

Figures 0, 1, 2 and 8 also need the ReS photos (--data) and the depth cache (--cache). The others read only CSV/JSON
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


# Reference style (user-supplied architecture figure): pastel rounded panels, bold serif titles, real thumbnails.
ARCH = dict(geo=("#dde3f3", "#b3bfe2"), card=("#f3f5fc", "#cfd6ee"), top=("#ece4f5", "#c9b6e2"),
            stage=("#dbe9f8", "#b2cdee"), bottom=("#e3f1dc", "#b6d9a8"), model=("#e8dcf5", "#9f82c8"),
            merge=("#fdeec0", "#e6c76f"), todo=("#f6f6f6", "#9a9a9a"))


def panel(ax, x, y, w, h, colors, title=None, title_at="left", size=6.8, dashed=False, r=0.55, lw=0.9):
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=(0, (4, 3)) if dashed else "-"))
    if title:
        tx = x + 0.4 if title_at == "left" else x + w / 2
        ax.text(tx, y + h - 0.32, title, ha="left" if title_at == "left" else "center", va="top", fontsize=size,
                fontweight="bold", color=INK, linespacing=1.15)


def thumb(ax, img, x, y, w, cmap=None, vmin=None, vmax=None):
    """Place an image with its true aspect ratio; return (h, to_data, clip) for vector overlays."""
    H, W = img.shape[:2]; h = w * H / W
    ax.imshow(img, extent=(x, x + w, y, y + h), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="lanczos", zorder=3)
    clip = Rectangle((x, y), w, h, transform=ax.transData, fill=False, ec="#8c8c8c", lw=0.5, zorder=4)
    ax.add_patch(clip)
    return h, (lambda u, v: (x + np.asarray(u) / W * w, y + h - np.asarray(v) / H * h)), clip


def flow(ax, pts, head=True, color=INK, lw=1.1):
    pts = np.asarray(pts, float)
    if len(pts) > 2:
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, solid_capstyle="round", zorder=2)
    ax.add_patch(FancyArrowPatch(tuple(pts[-2]), tuple(pts[-1]), arrowstyle="-|>" if head else "-",
                                 mutation_scale=8, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=2))


def fig_architecture(data, cache, case="p38_1"):
    import cv2
    from data import destination, load_photo
    from scale_model import anchor
    from geometry.support import ransac_planes
    from translation_v2.calibration import Calibrator, features
    from translation_v2.estimator import Estimator
    from translation_v2.hypotheses import _samples, generate
    with np.load(Path(cache) / f"{case}.npz") as z:
        depth, mask = z["depth"], z["annotation"]
    photo = load_photo(data, case)[..., ::-1].copy()
    pair, d = case.split("_"); target = load_photo(data, f"{pair}_{3 - int(d)}")[..., ::-1]
    _, ext, _ = destination(data, case, depth.shape); q = anchor(ext); c = anchor(mask)
    hz = json.loads((RES / "geocalib_res.json").read_text())[case]; lam = np.array(hz["lam"])
    seed = zlib.crc32(case.encode())
    hyps, ctx = generate(depth, mask, q, rng=np.random.default_rng(seed), horizon=(lam, np.array(hz["cov"])))
    art = json.loads((REPO / "studio_assets/v2_estimator.json").read_text())
    est_m, cal = Estimator.from_dict(art["estimator"]), Calibrator.from_dict(art["calibrator"])
    est = est_m.predict(hyps, ctx); obs = est_m.observations(hyps, ctx)
    lo, hi = cal.interval(est.log_scale, features(est, hyps, ctx), 0.2); lo, hi = float(lo[0]), float(hi[0])
    rec = {r["case"]: r for r in json.loads((RES / "hypotheses_res_h3.json").read_text())}[case]
    y_true = rec["label"]["y"]
    Hh, Ww = depth.shape
    u, v, zz = _samples(depth, mask, c, q, max(4, round(0.045 * min(Hh, Ww))))
    planes = ransac_planes(u, v, zz, max(Hh, Ww), np.random.default_rng(seed))
    hx = np.array([0, Ww - 1]); hy = -(lam[0] * hx + lam[2]) / lam[1]
    m = mask > 0
    removed = photo.copy(); removed[m] = 255
    # placement preview: the selected pixels resized by s_hat with their base at q (hole left unfilled)
    s_hat = math.exp(est.log_scale); bx, by, bw, bh = cv2.boundingRect(mask)
    crop, cm = photo[by:by + bh, bx:bx + bw], m[by:by + bh, bx:bx + bw].astype(np.uint8)
    nw, nh = max(1, round(bw * s_hat)), max(1, round(bh * s_hat))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR); cm = cv2.resize(cm, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    placed = removed.copy(); x0, y0 = int(round(q[0] - nw / 2)), int(round(q[1] - nh))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + nw, Ww), min(y0 + nh, Hh)
    sub = cm[ya - y0:yb - y0, xa - x0:xb - x0]
    placed[ya:yb, xa:xb][sub] = crop[ya - y0:yb - y0, xa - x0:xb - x0][sub]

    with plt.rc_context({"font.serif": ["Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix"}):
        fig, ax = plt.subplots(figsize=(7.2, 7.2 * 18.2 / 38)); ax.set_xlim(0, 38); ax.set_ylim(0, 18.2)
        ax.set_aspect("equal"); ax.axis("off")
        lab = dict(ha="center", va="top", fontsize=5.6, color=INK, linespacing=1.15)
        dot = dict(ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=6)

        # input
        h, P, clip = thumb(ax, photo, 0.2, 9.0, 3.4)
        ax.contour(*np.meshgrid(*P(np.arange(Ww), np.arange(Hh))), m, levels=[0.5], colors=[BLUE], linewidths=0.6, zorder=5)
        ax.add_patch(FancyArrowPatch(P(*c), P(*q), arrowstyle="-|>", mutation_scale=5, lw=0.8, color="white", zorder=6))
        ax.plot(*P(*c), "o", **dot); ax.plot(*P(*q), "o", **dot)
        ax.text(1.9, 8.75, "Input $I$\nselection, drag $c\\rightarrow q$", **lab)
        flow(ax, [(3.7, 10.3), (4.15, 10.3)])

        # shared geometry
        panel(ax, 4.2, 2.5, 4.9, 15.4, ARCH["geo"], "Shared Geometry\nEstimation", title_at="center", size=6.0)
        cards = [(11.85, "Segmentation", "$M$"), (7.2, "Metric Depth", "$\\hat Z$"), (2.75, "Camera / Horizon", "$\\ell_\\infty$")]
        for k, (cy, title, sym) in enumerate(cards):
            panel(ax, 4.45, cy, 4.4, 4.15, ARCH["card"], title, title_at="center", size=5.8, r=0.4, lw=0.6)
            if k == 0:
                thumb(ax, np.where(m, 255, 0).astype(np.uint8), 5.0, cy + 0.55, 2.75, cmap="gray", vmin=0, vmax=255)
            elif k == 1:
                thumb(ax, depth, 5.0, cy + 0.55, 2.75, cmap="turbo_r")
            else:
                h2, P2, cl2 = thumb(ax, photo, 5.0, cy + 0.55, 2.75)
                ax.plot(*P2(hx, hy), color=ORANGE, lw=1.0, zorder=5, clip_path=cl2)
            ax.text(8.25, cy + 0.55 + 1.03, sym, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)

        # branch split
        ax.plot([9.1, 9.6], [10.3, 10.3], color=INK, lw=1.1, zorder=2)
        flow(ax, [(9.6, 10.3), (9.6, 13.3), (10.05, 13.3)]); flow(ax, [(9.6, 10.3), (9.6, 5.3), (10.05, 5.3)])

        # scale branch
        panel(ax, 10.1, 9.1, 21.3, 8.8, ARCH["top"], "Scale Branch (Geometric Evidence and Fusion)")
        panel(ax, 10.4, 9.4, 11.7, 7.3, ARCH["stage"], "Stage 1: Geometric Scale Hypotheses", title_at="center", size=6.2, r=0.45, lw=0.7)
        tw = 3.4
        h, P, cl = thumb(ax, depth, 10.65, 12.0, tw, cmap="turbo_r")
        for pt in (c, q):
            ax.plot(*P(*pt), "o", **dot)
        ax.text(10.65 + tw / 2, 11.75, "H1: depth ratio\n$\\hat Z_c\\,/\\,\\hat Z_q$", **lab)
        h, P, cl = thumb(ax, (photo * 0.45 + 255 * 0.55).astype(np.uint8), 14.5, 12.0, tw)
        for k, pl in enumerate(planes[:3]):
            sp = pl.support
            ax.scatter(*P(sp[:, 0], sp[:, 1]), s=0.35, color=[BLUE, AQUA, ORANGE][k], linewidths=0, zorder=5, clip_path=cl)
        ax.text(14.5 + tw / 2, 11.75, "H2$_k$: support plane\n$\\lambda_k^{\\top}\\tilde q\\,/\\,\\lambda_k^{\\top}\\tilde c$", **lab)
        h, P, cl = thumb(ax, photo, 18.35, 12.0, tw)
        ax.plot(*P(hx, hy), color=ORANGE, lw=1.0, zorder=5, clip_path=cl)
        for pt in (c, q):
            yh = -(lam[0] * pt[0] + lam[2]) / lam[1]
            ax.plot(*P([pt[0], pt[0]], [yh, pt[1]]), color="white", lw=0.6, ls=(0, (2, 1.5)), zorder=5, clip_path=cl)
            ax.plot(*P(*pt), "o", **dot)
        ax.text(18.35 + tw / 2, 11.75, "H3: horizon\n$\\ell_\\infty^{\\top}\\tilde q\\,/\\,\\ell_\\infty^{\\top}\\tilde c$", **lab)
        flow(ax, [(22.1, 13.0), (22.6, 13.0)])

        panel(ax, 22.6, 9.4, 8.5, 7.3, ARCH["stage"], "Stage 2: Reliability-Aware Fusion", title_at="center", size=5.9, r=0.45, lw=0.7)
        panel(ax, 22.8, 12.3, 1.95, 1.4, ARCH["model"], r=0.3, lw=0.8)
        ax.text(23.775, 13.0, "$\\sigma_j(\\phi)$", ha="center", va="center", fontsize=7.5, color=INK, fontweight="bold")
        flow(ax, [(24.75, 13.0), (25.05, 13.0)])
        ax.add_patch(plt.Circle((25.5, 13.0), 0.45, fc="white", ec=INK, lw=0.9, zorder=3))
        ax.text(25.5, 13.0, "$\\Pi$", ha="center", va="center", fontsize=8, color=INK, zorder=4)
        flow(ax, [(25.95, 13.0), (26.3, 13.0)])
        ia = ax.inset_axes([26.3, 12.15, 4.55, 3.3], transform=ax.transData)
        cols = {"H1": BLUE, "H2": AQUA, "H3": ORANGE, "H23": ORANGE}
        mus = [o.implied[0] for o in obs] + [est.log_scale, y_true]
        xs = np.linspace(min(mus) - 0.5, max(mus) + 0.5, 400)
        for o in obs:
            mu, var = o.implied
            ia.plot(xs, np.exp(-0.5 * (xs - mu) ** 2 / var) / math.sqrt(2 * math.pi * var), color=cols[o.name], lw=0.9)
        pdf = np.exp(-0.5 * (xs - est.log_scale) ** 2 / est.sd ** 2) / (est.sd * math.sqrt(2 * math.pi))
        ia.fill_between(xs, pdf, color=INK, alpha=0.18, lw=0); ia.plot(xs, pdf, color=INK, lw=1.1)
        ia.axvspan(lo, hi, color=GRAY, alpha=0.18, lw=0)
        ia.axvline(y_true, color=INK, lw=0.7, ls=(0, (2, 1.5)))
        ia.set_yticks([]); ia.tick_params(labelsize=4.8, length=1.5, pad=1)
        ia.spines["left"].set_visible(False)
        ia.text(1.0, 0.98, "log $s$", transform=ia.transAxes, ha="right", va="top", fontsize=5, color=INK2)
        ia.set_facecolor("white")
        ax.text(23.775, 12.1, "reliability", **lab)
        ax.text(26.65, 11.3, "black: fused $\\hat y\\pm\\hat\\sigma$;  gray band: 80 % interval\ncolour: H1 / H2$_k$ / H3;  dashed: annotated $y$", **dict(lab, fontsize=4.9))

        # placement branch
        panel(ax, 10.1, 2.5, 21.3, 6.15, ARCH["bottom"], "Placement Branch (Removal and Re-rendering)")
        bx0 = [10.6, 15.3, 20.0, 24.7]
        thumb(ax, removed, bx0[0], 4.35, tw)
        ax.text(bx0[0] + tw / 2, 4.1, "$I_b = I \\odot (1-M)$", **lab)
        h, P, cl = thumb(ax, placed, bx0[1], 4.35, tw)
        ax.plot(*P(*q), "o", **dot)
        ax.text(bx0[1] + tw / 2, 4.1, "Resize by $\\hat s$,\nbase at $q$", **lab)
        for xx, txt, cap in ((bx0[2], "LaMa\n(optional)", "Hole Inpainting\nnot evaluated"),
                             (bx0[3], "Stage E", "Layered Compositing\nproposed")):
            panel(ax, xx, 4.35, tw, tw * Hh / Ww, ARCH["todo"], r=0.25, dashed=True, lw=0.7)
            ax.text(xx + tw / 2, 4.35 + tw * Hh / Ww / 2, txt, ha="center", va="center", fontsize=6.2, color=INK2)
            ax.text(xx + tw / 2, 4.1, cap, **lab)
        ymid = 4.35 + tw * Hh / Ww / 2
        for xa_ in bx0[:-1]:
            flow(ax, [(xa_ + tw + 0.1, ymid), (xa_ + 4.7 - 0.1, ymid)])

        # merge and output
        panel(ax, 31.8, 8.75, 2.8, 2.9, ARCH["merge"], r=0.35, lw=0.8)
        ax.text(33.2, 10.2, "Scale +\nPlacement", ha="center", va="center", fontsize=5.6, fontweight="bold", color=INK, linespacing=1.15)
        flow(ax, [(31.4, 13.3), (33.2, 13.3), (33.2, 11.65)]); flow(ax, [(28.1, ymid), (33.2, ymid), (33.2, 8.75)])
        flow(ax, [(34.6, 10.2), (34.75, 10.2), (34.76, 10.2)], head=False)
        h, P, cl = thumb(ax, target, 34.75, 9.0, 3.05)
        tx, ty, tw_, th_ = cv2.boundingRect(ext)
        ax.add_patch(Rectangle(P(tx, ty + th_), tw_ / Ww * 3.05, th_ / Hh * h, fill=False, ec="white", lw=0.7, ls=(0, (2, 1.5)), zorder=6))
        pw, ph = bw * s_hat, bh * s_hat
        ax.add_patch(Rectangle(P(q[0] - pw / 2, q[1]), pw / Ww * 3.05, ph / Hh * h, fill=False, ec=ORANGE, lw=0.9, zorder=6))
        ax.text(36.27, 8.75, f"Output $\\hat s$ = {s_hat:.2f}\n80 %: [{math.exp(lo):.2f}, {math.exp(hi):.2f}]\n"
                f"annotated $s$ = {math.exp(y_true):.2f}", **dict(lab, fontsize=5.3))

        # legend
        panel(ax, 0.2, 0.15, 37.6, 1.85, ("white", "#a6a6a6"), dashed=True, r=0.45, lw=0.7)
        ly = 1.07; lt = dict(ha="left", va="center", fontsize=5.4, color=INK, linespacing=1.1)
        panel(ax, 0.8, ly - 0.45, 1.3, 0.9, ARCH["model"], r=0.2, lw=0.7)
        ax.text(1.45, ly, "$\\sigma_j$", ha="center", va="center", fontsize=7, color=INK)
        ax.text(2.35, ly, ": heteroscedastic\n  reliability model", **lt)
        ax.add_patch(plt.Circle((7.9, ly), 0.42, fc="white", ec=INK, lw=0.8))
        ax.text(7.9, ly, "$\\Pi$", ha="center", va="center", fontsize=7, color=INK)
        ax.text(8.5, ly, ": Gaussian-product fusion over\n  compatible hypotheses + outlier", **lt)
        rng_ = np.random.default_rng(1)
        for k, col in enumerate([BLUE, AQUA, ORANGE]):
            pts = rng_.normal(0, 0.12, (14, 2)) + [16.0 + 0.35 * k, ly + 0.15 * (k - 1)]
            ax.scatter(pts[:, 0], pts[:, 1], s=0.8, color=col, linewidths=0)
        ax.text(16.95, ly, ": RANSAC support-plane\n  inliers (icon)", **lt)
        ax.plot([23.0, 24.2], [ly, ly], color=ORANGE, lw=1.2)
        ax.text(24.4, ly, ": GeoCalib horizon $\\ell_\\infty$", **lt)
        panel(ax, 30.1, ly - 0.45, 1.3, 0.9, ARCH["todo"], dashed=True, r=0.2, lw=0.7)
        ax.text(31.65, ly, ": proposed or optional,\n  not evaluated in V2", **lt)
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
    T = json.loads((RES / "paper_tables/typical.json").read_text())   # fixed rule: experiments/v2/paper_tables.py
    good, bad = T["typical"], T["worst"]
    pct = "/".join(str(q) for q in T["percentiles"])
    fig, axs = plt.subplots(2, 6, figsize=(7.2, 2.55), gridspec_kw=dict(wspace=0.03, hspace=0.3))
    for row, cases, tag in ((0, good, f"typical ({pct}th pct.)"), (1, bad, "highest error")):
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


# ------------------------------------------------------------------ Fig 9 magnitude sweep
def fig_magnitude():
    M = rows(RES / "paper_tables/magnitude.csv")
    bins = list(dict.fromkeys(r["bin"] for r in M)); arms = [("E1", "#b0b0b0", "s"), ("E2", "#6f6f6f", "^"), ("E12", BLUE, "o")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw=dict(wspace=0.28))
    for k, (a, col, mk) in enumerate(arms):
        R = [next(r for r in M if r["bin"] == b and r["arm"] == a) for b in bins]
        x = np.arange(len(bins)) + (k - 1) * 0.2
        for ax, key, lo, hi in ((axs[0], "mean_abs_log", "lo", "hi"), (axs[1], "bias", "bias_lo", "bias_hi")):
            v = np.array([float(r[key]) for r in R])
            ax.vlines(x, [float(r[lo]) for r in R], [float(r[hi]) for r in R], color=col, lw=1.6)
            ax.plot(x, v, mk, ms=5, color=col, mec="white", mew=0.8, label=ARM_LABEL[a], ls="none")
    n = [next(r for r in M if r["bin"] == b)["n"] for b in bins]
    for ax in axs:
        ax.set_xticks(range(len(bins))); ax.set_xticklabels([f"{b}\nn={m}" for b, m in zip(bins, n)], fontsize=6.5)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("annotated scale $s$", fontsize=7.5)
    axs[0].set_ylabel("mean |Δ log s|", fontsize=7.5); axs[0].set_title("(a) error by scale magnitude", fontsize=8)
    axs[1].axhline(0, color=INK2, lw=0.8); axs[1].set_ylabel("mean signed error  $\\hat y - y$", fontsize=7.5)
    axs[1].set_title("(b) signed bias: shrinkage overestimated, growth underestimated", fontsize=8)
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper center")
    save(fig, "fig9_magnitude")


# ------------------------------------------------------------------ Fig 0 problem illustration
def fig_teaser(data, cache):
    """Fixed rule: the median annotated enlargement among non-truncated moves with s > 1.1 (nearest rank, ties by
    case id), shown with the E0, E2 and E12 boxes."""
    import cv2
    from data import destination, load_photo
    from scale_model import anchor
    P = rows(RES / "phase5/predictions.csv")
    grow = sorted((r for r in P if r["truncated"] == "0" and float(r["y"]) > math.log(1.1)),
                  key=lambda r: (float(r["y"]), r["case"]))
    r = grow[math.ceil(0.5 * len(grow)) - 1]
    case = r["case"]
    with np.load(Path(cache) / f"{case}.npz") as z:
        mask = z["annotation"]
    pair, d = case.split("_"); src = load_photo(data, case)[..., ::-1]; dst = load_photo(data, f"{pair}_{3 - int(d)}")[..., ::-1]
    _, ext, _ = destination(data, case, mask.shape); q = anchor(ext); c = anchor(mask)
    x, y0, w, h = cv2.boundingRect(mask)
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.45), gridspec_kw=dict(wspace=0.04))
    axs[0].imshow(src); axs[0].contour(mask > 0, levels=[0.5], colors=[BLUE], linewidths=0.8)
    axs[0].plot(*c, "o", ms=3, mfc="white", mec=INK, mew=0.6)
    axs[0].set_title("(a) source, contact $c$", fontsize=6.5, pad=2)
    axs[1].imshow(dst)
    tx, ty, tw, th = cv2.boundingRect(ext)
    axs[1].add_patch(Rectangle((tx, ty), tw, th, fill=False, ec="white", lw=0.9, ls=(0, (2, 1.5))))
    for key, col in (("E0", GRAY), ("E2", "#6f6f6f"), ("E12", ORANGE)):
        s_ = math.exp(float(r[key])); pw, ph = w * s_, h * s_
        axs[1].add_patch(Rectangle((q[0] - pw / 2, q[1] - ph), pw, ph, fill=False, ec=col, lw=1.0))
    axs[1].plot(*q, "o", ms=3, mfc="white", mec=INK, mew=0.6)
    axs[1].set_title(f"(b) destination, $s$ = {math.exp(float(r['y'])):.2f}", fontsize=6.5, pad=2)
    axs[1].set_xlim(0, dst.shape[1]); axs[1].set_ylim(dst.shape[0], 0)
    for a in axs:
        a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    save(fig, "fig0_teaser")
    return case, {k: round(math.exp(float(r[k])), 2) for k in ("y", "E0", "E2", "E12")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("/home/user/liyaojiang1998/pixelman/datasets/ReS"))
    ap.add_argument("--cache", type=Path, default=Path("/home/user/v2-cache"))
    a = ap.parse_args()
    fig_magnitude(); fig_compression(); fig_ablation(); fig_strata(); fig_calibration(); fig_seeds()
    if a.data.exists() and a.cache.exists():
        fig_architecture(a.data, a.cache); fig_teaser(a.data, a.cache); fig_hypotheses(a.data, a.cache)
        fig_qualitative(a.data, a.cache)
    else:
        print("skipped figures 0, 1, 2 and 8 (ReS photos / depth cache not found)")
