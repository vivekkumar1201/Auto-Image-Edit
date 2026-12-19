# Estimating 3D Object Translation from a Single Drop Point Using Competing Support Surfaces

[PDF](manuscript.pdf) · [Word](manuscript.docx) · [LaTeX source](manuscript.tex) · [Overleaf ZIP](../../downloads/Object-Translation-Overleaf.zip) · [Figures](figures/) · [Scripts](study/) · [Results](results/)

For Overleaf, download the ZIP and select **New Project → Upload Project**. The archive contains main.tex and all seven referenced images. Use pdfLaTeX. The main file matches manuscript.tex.

A LaTeX build uses pdfLaTeX twice with Latin Modern, geometry, booktabs, microtype, placeins, amsmath, amssymb, graphicx and hyperref. Run bash paper/journal/build.sh from the project root. The last step uses Python 3 and Pandoc 3.1.11.1 to regenerate Word with editable equations. The PDF is the layout reference.

## Evidence map

Paths start at the [repository root](../../). File names on the same row share the preceding directory. This extension runs on top of Auto-Image-Edit revision 80299c72a7e843c47c8ed63d369c388501e8deb8. It leaves the interactive editor unchanged.

| Paper tables | Source |
|---|---|
| 1–3 | Cited papers and implementations, translation.py, studio_models.py and experiment scripts |
| 4 and 6 | experiments/translation/results/photos.csv and photos_summary.csv, experiments/scale/results/contrasts.csv |
| 5 | paper/journal/results/depth_summary.csv, features.csv, coefficients.csv, inference.csv and depth_scores.csv |
| 7 | experiments/translation/results/foreground.csv, foreground_summary.csv, foreground_contrasts.csv and foreground_fits.json |
| 8–9 | experiments/translation/results/stress.csv and stress_summary.csv. Earlier seed in synthetic.csv |
| 10–11 | paper/journal/results/intent.csv, budget.csv and ranking.csv |
| 12 | paper/journal/results/shift.csv and shift_summary.csv |
| 13 | paper/journal/results/features.csv and depth_summary.csv |
| 14–15 | experiments/scale/results/prompt_summary.csv, prompt_contrasts.csv, render_audit.csv, rgb_summary.csv and prompt_rgb_summary.csv |
| 16–17 | experiments/scale/results/offsets.csv, cycles.csv and visible/summary.csv, paper/journal/results/sensitivity.csv |
| 18 | paper/journal/results/timing.csv |

For Table 11 use the eligible column for random allocation among distinct alternatives. The random column instead allows wasted questions on identical candidates. The signed change columns in budget.csv compare against the no-query midpoint with fixed ordering. For the paper's re-ranked intervals use ranking.csv. Table 12 includes a new independent seed with matched variants. Both intention studies use analytic geometry and simulated answers. The oracle in Table 13 selects by target width only after prediction.

[Translation benchmark](../../experiments/translation/results/) · [Scale and RGB benchmark](../../experiments/scale/results/) · [Journal tables](results/) · [Research history](../README.md)

## Verification without inference

Use Python 3.12. The first three commands check archived arithmetic without new model inference. The fourth verifies the downloadable archives against the source tree. Run `python downloads/package.py` to rebuild them after changes. Unit tests require the studio dependencies.

```sh
python paper/journal/study/check.py
python experiments/translation/verify.py
python experiments/scale/verify.py experiments/scale/results
python downloads/package.py --check
python -m unittest -q
```

## Rerunning the study

Use a fresh extraction to preserve the distributed measurements. Activate a Python 3.12 environment and install requirements-studio.txt. The repository README covers PyTorch CPU wheels. The four pretrained files are downloaded and checked by studio_models.py. Dataset and model files are excluded from this archive. Use them in accordance with the original source terms.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python studio_models.py
python experiments/placement/fetch_res.py ../res-data
python experiments/scale/prepare.py ../res-data ../scale-cache
python experiments/scale/prompts.py ../res-data ../scale-cache ../prompt-cache
python experiments/translation/benchmark.py ../res-data ../scale-cache ../replay --prompts ../prompt-cache
bash paper/journal/study/run.sh ../res-data ../scale-cache ../depth-cache
python paper/journal/study/check.py
```

The replay uses the frozen, pair-held-out coefficients from experiments/scale/results/weights.json. Follow experiments/scale/README.md to refit them, regenerate the RGB audit or rebuild the two example galleries. The previously recorded colour audit was checked from saved scores. It was not rerun for all images. The main translation benchmark was rerun with the original caches. Both depth checkpoints were independently run on all sources. The new comparison refits all regressions, checks agreement with the original outdoor maps and applies the same coefficients to point masks. Timing depends on the computer and CPU load. Use a separate interpreter with NumPy and Matplotlib for python paper/journal/study/figures.py to reproduce the plots.

For the synthetic experiments alone, run intent.py, sensitivity.py and shift.py from paper/journal/study, passing paper/journal/results as their sole argument in each case. The sensitivity script uses the supplied photographic features.csv. The support estimator in study/support.py calls the existing fit_strip implementation and extrapolates the two fitted inverse depths. The budget policy is evaluated offline. No human study, calibrated physical capture or execution of external generative editing systems is represented by these scores.
