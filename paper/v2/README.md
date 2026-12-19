# V2 manuscript

Version 2.3 (19 December 2026) adds Amendment 3 (see "Changes from V2.2"). Version 2.2 added the Amendment 2 corrections that followed an external review of V2.1 (see
"Changes from V2.1" below). Version 2.1 uses the IEEE journal format and the paper structure of the reference manuscript the
user supplied (a hybrid depth and 3D-aware portrait-rectification paper). That reference shaped the structure and
presentation only. None of its numbers, and none of its text, appear here.

| File | Content |
|---|---|
| `manuscript.tex` | LaTeX source (`IEEEtran` journal class, `cite`, `IEEEtran.bst`) |
| `manuscript.pdf` | Compiled PDF (11 pages, two columns) |
| `manuscript.docx` | Editable Word version (pandoc; PNG figures; equations as Word math) |
| `references.bib` | 34 references: the 30 verified in Phase 2 (`docs/v2/LITERATURE_SURVEY.md`) and 4 added in V2.1, each checked on Crossref (Fried 2016, Alhawwary 2026, Niklaus 2020, Efron 1993) |
| `figures/` | 10 figures as SVG (editable), PDF (vector) and PNG (300 dpi), plus `make_figures.py` |
| `build.sh` | Rebuilds the PDF, Word file and Overleaf ZIP (`bash paper/v2/build.sh [DATA CACHE]`) |
| `archive/v2.2-ieee/` | V2.2 as merged in commit `9f1ed43` (frozen baseline), kept unchanged |
| `archive/v2.1-ieee/` | V2.1 (IEEE, 10 pages) as merged in commit `9669eda`, kept unchanged |
| `archive/v2.0-article/` | V2.0 (article class, 14 pages), kept unchanged |
| `../../downloads/Object-Relocation-V2-Overleaf.zip` | Overleaf upload (main.tex, bib, PDF figures), checked to compile on its own |

## Changes from V2.2

* **Amendment 3 (Section VII-G).** The learned-variance conformal interval is compared with a constant-width one over
  100 pair splits. The constant width is narrower in all 100 at similar coverage. The abstract, contributions,
  discussion and conclusion now say that the learned uncertainty adds nothing on ReS.
* **Deployed interval.** It is now constant width (Section VI), and Figure 1 was redrawn with it.
* **Appendix A.** The first extraction command now passes `--registered`, so it no longer overwrites the registered
  hypotheses with the amended features. The Amendment 3 command was added.

## Changes from V2.1

Every change follows `docs/v2/PREREGISTRATION.md`, Amendment 2, which was committed before its results were computed.
The results are in `docs/v2/PHASE5_RESULTS.md` §11.

* **New Section VII-H and Table VII (post hoc).** The protocol was rerun under three corrections: the H23 gate
  features, identity and continuity scaling, and pair-split calibration. E12 changes by less than 0.001, and the
  primary comparison is unchanged.
* **H23 description.** The registered gated configurations never used H23; the paper now says so.
* **Compression claim moderated.** "Dominant error" is replaced by the exact decomposition: compression 47.6 %,
  residual variation 49.7 %, bias 2.7 %. The abstract, contributions, Sections IV-E and VII-G, the discussion and
  the conclusion were changed.
* **Calibration.** The paper now describes the split procedure and reports 95 % coverage of 0.95, with intervals
  of about ×9 (the registered procedure gave 0.88, about ×4).
* **New open defect.** One-pixel continuity still fails for other-surface plane hypotheses (Limitations).
* **Figure 1** was redrawn from the refitted deployed estimator (configuration c1).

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
