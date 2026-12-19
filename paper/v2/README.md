# V2 manuscript

| File | Content |
|---|---|
| `manuscript.tex` | LaTeX source (article class, natbib, `unsrtnat`) |
| `manuscript.pdf` | Compiled PDF (14 pages) |
| `manuscript.docx` | Editable Word version (pandoc; PNG figures; equations as Word math) |
| `references.bib` | 30 references, each verified in Phase 2 (`docs/v2/LITERATURE_SURVEY.md`) |
| `figures/` | 8 figures as SVG (editable), PDF (vector) and PNG (300 dpi), plus `make_figures.py` |
| `build.sh` | Rebuilds the PDF, Word file and Overleaf ZIP (`bash paper/v2/build.sh [DATA CACHE]`) |
| `../../downloads/Object-Relocation-V2-Overleaf.zip` | Overleaf upload (main.tex, bib, PDF figures), checked to compile on its own |

* **Evidence trail:** every number comes from `experiments/v2/results/` (see `docs/v2/PHASE5_RESULTS.md` and
  `docs/v2/PHASE6_ONDEVICE.md`). Tables are the CSVs there; no number was typed in without its source file.
* **Previous manuscripts** in `paper/journal/` and `paper/*.{md,pdf,docx}` are unchanged.

## Known gaps

* Figure style: the brief asks to follow `Background_Reprojection.pdf`. That file never arrived, so the figures use a
  neutral academic style.
* No figure yet for the background-reprojection relation (the same paper is needed) or for the experimental setup.
* Authors are withheld; add them before submission.
* Journal fit: `docs/v2/JOURNAL_FIT.md`.
