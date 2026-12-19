"""Show preselected quantiles of the change in width error with a 10% padded box."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def draw(args):
    with (args.results / "prompt_moves.csv").open() as stream:
        scores = {
            (r["case"], r["prompt"]): float(r["ape"])
            for r in csv.DictReader(stream)
            if r["rule"] == "combined"
        }
    cases = [name for name, p in scores if p == "point"]
    cases.sort(key=lambda n: scores[n, "box10"] - scores[n, "point"])
    fig, axes = plt.subplots(3, 5, figsize=(11, 5.9), layout="constrained")
    for ax, title in zip(
        axes[0], ["Point selection", "Box selection", "Point edit", "Box edit", "Reference photo"]
    ):
        ax.set_title(title, fontsize=11, color="#183954", fontweight="bold")
    for row, q in enumerate([0.1, 0.5, 0.9]):
        name = cases[round(q * (len(cases) - 1))]
        other = name[:-1] + str(3 - int(name[-1]))
        with (
            np.load(args.cache / (name + ".npz")) as cache,
            np.load(args.prompts / (name + ".npz")) as prompts,
        ):
            masks = [cache["sam"], prompts["box10"]]
            point = cache["point"]
            source = (
                Image.open(args.data / (name + ".jpg")).convert("RGB").resize(masks[0].shape[::-1])
            )
            for col, mask in enumerate(masks):
                ax = axes[row, col]
                ax.imshow(source)
                ax.contour(mask, levels=[127], colors=["#21f4bb"], linewidths=1.1)
                if col == 0:
                    ax.scatter(*point, s=22, c="#ffce43", edgecolors="#111111", linewidths=0.6)
        for col, mode in [(2, "sam"), (3, "box10")]:
            axes[row, col].imshow(Image.open(args.renders / f"{name}_{mode}_combined.png"))
            p = "point" if col == 2 else mode
            axes[row, col].set_xlabel(f"{scores[name, p]:.1f}% error", fontsize=10, color="#183954")
        axes[row, 4].imshow(Image.open(args.data / (other + ".jpg")))
        axes[row, 0].set_ylabel(name.replace("_", " / "), fontsize=10, color="#183954")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        print(name, scores[name, "point"], scores[name, "box10"])
    fig.savefig(args.output, dpi=210, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cache", "prompts", "results", "renders", "output"):
        parser.add_argument(key, type=Path)
    draw(parser.parse_args())
