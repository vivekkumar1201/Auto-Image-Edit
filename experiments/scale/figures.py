import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(
    description="Make the comparison plot and the four-example contact sheet"
)
for key in ("results", "gallery", "output"):
    parser.add_argument(key, type=Path)
args = parser.parse_args()
root = args.output
root.mkdir(parents=True, exist_ok=True)
r = args.results
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "text.color": "#14334d",
        "axes.labelcolor": "#14334d",
    }
)
fig, ax = plt.subplots(4, 5, figsize=(10, 6.5))
for k, name in enumerate(["p1_2", "p2_1", "p2_2", "p3_1"]):
    im = np.asarray(Image.open(args.gallery / (name + ".png")))
    for j, tile in enumerate(np.hsplit(im, 5)):
        a = ax[k, j]
        a.imshow(tile)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if j == 0:
            a.set_ylabel(name.replace("_", " / "), fontsize=10)
        if k == 0:
            a.set_title(
                [
                    "Input",
                    "Destination photo",
                    "Fixed · annotation",
                    "Calibrated · annotation",
                    "Calibrated · click",
                ][j],
                fontsize=10,
                weight="bold",
            )
fig.subplots_adjust(left=0.04, right=0.997, bottom=0.01, top=0.935, hspace=0.018, wspace=0.025)
fig.savefig(root / "gallery.jpg", dpi=230, bbox_inches="tight", pad_inches=0.01)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
rows = list(csv.DictReader((r / "contrasts.csv").open()))
for i, (m, a) in enumerate(zip(["annotation", "sam"], axes)):
    selected = [x for x in rows if x["mask"] == m and x["metric"] == "ape"]
    a.axvline(0, color="#758793", ls="--", lw=1)
    for j, x in enumerate(selected):
        c = "#007868" if j == 0 else "#386290"
        a.plot([float(x["lo"]), float(x["hi"])], [j, j], color=c, lw=2)
        a.scatter(float(x["delta"]), j, color=c, s=32, zorder=3)
    a.set_yticks(
        range(7),
        [
            "Fixed",
            "Cursor",
            "Cursor + fallback",
            "Support",
            "Raw ratio",
            "Vertical fit",
            "Depth fit",
        ],
    )
    a.set_ylim(6.65, -0.65)
    a.set_xlim(-25, 7)
    a.set_title(["Annotated selection", "Point-prompted MobileSAM"][i], weight="bold", loc="left")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Change in mean width error (percentage points)")
fig.tight_layout()
fig.savefig(root / "contrasts.png", dpi=235, bbox_inches="tight")
