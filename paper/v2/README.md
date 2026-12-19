# V2 manuscript

Version 2.1 (19 December 2026) uses the IEEE journal format and the paper structure of the reference manuscript the
user supplied (a hybrid depth and 3D-aware portrait-rectification paper). That reference shaped the structure and
presentation only. None of its numbers, and none of its text, appear here.

| File | Content |
|---|---|
| `manuscript.tex` | LaTeX source (`IEEEtran` journal class, `cite`, `IEEEtran.bst`) |
| `manuscript.pdf` | Compiled PDF (10 pages, two columns) |
| `manuscript.docx` | Editable Word version (pandoc; PNG figures; equations as Word math) |
| `references.bib` | 34 references: the 30 verified in Phase 2 (`docs/v2/LITERATURE_SURVEY.md`) and 4 added in V2.1, each checked on Crossref (Fried 2016, Alhawwary 2026, Niklaus 2020, Efron 1993) |
| `figures/` | 10 figures as SVG (editable), PDF (vector) and PNG (300 dpi), plus `make_figures.py` |
| `build.sh` | Rebuilds the PDF, Word file and Overleaf ZIP (`bash paper/v2/build.sh [DATA CACHE]`) |
| `archive/v2.0-article/` | The previous version (article class, 14 pages), kept unchanged |
| `../../downloads/Object-Relocation-V2-Overleaf.zip` | Overleaf upload (main.tex, bib, PDF figures), checked to compile on its own |

## Changes from V2.0

* **Format:** IEEE two-column journal layout, an abstract that states the main numbers, index terms, Roman-numbered
  sections, and Data, Implementation and Limitations-and-Discussion sections in the order the reference uses.
* **New analyses.** All of them are descriptive, were added after the registered run, are not adjusted for
  multiplicity, and are computed only from `experiments/v2/results/phase5/predictions.csv` by
  `experiments/v2/paper_tables.py`:
  * paired differences of E12 against six baselines on four metrics (Table III);
  * a scale-magnitude sweep with signed bias (Fig. 6). It shows that large *reductions* (s < 0.67, n = 26) are as
    unsolved as large enlargements. All arms are biased towards no change by about half a log unit at both ends;
  * subgroup intervals for the pre-registered strata (Table VI);
  * typical results at fixed error percentiles in place of the best cases (Fig. 9).
* **New theory:** first-order error propagation for the depth-ratio and horizon cues (Sec. III-C, Eq. 3–4). It is
  checked by `test_formulation_v2.py::test_error_propagation`.
* **New figures:**
  * Fig. 1 is the problem illustration (`fig0_teaser`). Its move is chosen by a fixed rule: the median enlargement
    among non-truncated moves with s > 1.1.
  * Fig. 6 is the magnitude sweep (`fig9_magnitude`).
  * Fig. 2 is the architecture, drawn in the reference panel style.
* **Cost table** (Table VII): parameter counts are read from the weight files (`experiments/v2/model_params.py`).
  GFLOPs were not measured. Timings are on Linux x86-64; there are no Apple Silicon numbers.
* **Corrections:**
  * E12 − E3 is −0.0225, which rounds to −0.022; V2.0 printed −0.023.
  * All three highest-error moves have truncated sources; V2.0 said two.
* **Dropped from the text:** the strata heat map (`fig5_strata`) is replaced by Table VI and is kept in `figures/`.

## Evidence trail

Every number comes from `experiments/v2/results/` (see `docs/v2/PHASE5_RESULTS.md` and `docs/v2/PHASE6_ONDEVICE.md`).
Tables are the CSV and JSON files there. The new tables are in `results/paper_tables/`. `test_v2_harness.py` checks
that they regenerate byte for byte. The previous manuscripts in `paper/journal/`, `paper/*.{md,pdf,docx}` and
`paper/v2/archive/` are unchanged.

## Known gaps

* No figure yet for the experimental setup.
* Authors and affiliations are placeholders; add them before submission.
* Journal fit is in `docs/v2/JOURNAL_FIT.md`. The IEEE layout matches TIP and TMM. CVIU and Pattern Recognition
  (Elsevier) would need `elsarticle`.
