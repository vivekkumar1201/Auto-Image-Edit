# V2 progress tracker

Legend: ✅ done · ◐ partial · — not started · ⛔ blocked (reason given)

| Component | Proposed | Implemented | Tested | Benchmarked | Outstanding |
|---|---|---|---|---|---|
| Phase 1: repo audit | ✅ | ✅ | ✅ | n/a | Patch-dependent items (defects 2, 4–7) |
| Foreground-table reproduction (58 moves, CIs, strata) | ✅ | ✅ `experiments/audit_v2/` | ✅ `test_audit_reproduction.py` | ✅ from released rows | Model re-inference possible (checkpoints from GitHub); not yet run |
| Manuscript Tables 3 & 5 (supplied masks) check | ✅ | ✅ | ✅ | ✅ | Ranked-click columns need patch |
| Defect 1 packaging guard | ✅ | ✅ `test_packaging.py` | ✅ mutation-checked | n/a | Re-run after patch applied |
| Defect 3 grouping | ✅ | ◐ (released CSVs verified) | ✅ | n/a | Check patch scripts |
| Defect 8 depth-only baseline | ✅ | ✅ (audit table) | ✅ | ✅ | Add to manuscript |
| Defects 2, 4, 5, 6, 7 | ✅ | ⛔ patch not received | — | — | Need patch |
| Phase 2 literature survey | ✅ | ✅ `docs/v2/LITERATURE_SURVEY.md`, `paper/v2/references.bib` | ✅ primary sources read (levels R/A/M) | n/a | Patent US 9,542,722 unverified (Google Patents blocked); Wide2Long full text not read |
| Phase 3 formulation | ✅ `docs/v2/FORMULATION.md` | n/a (theory) | ✅ 11 identity tests `test_formulation_v2.py`; empirical checks `experiments/audit_v2/heteroscedasticity.py` | ◐ in-sample only (β = 0.42 [0.24, 0.56]) | Held-out validation of Eq. 6; P1–P5 await Phase 5 |
| Phase 4: support geometry (`geometry/`) | ✅ | ✅ plane IRLS + RANSAC, vanishing-line scale, line fusion, horizon line + covariance | ✅ synthetic (`test_translation_v2.py`) | ✅ GeoCalib on 162 ReS photos | Support-surface test before fusing H3 |
| Phase 4: hypotheses H1/H2_k (`translation_v2/hypotheses.py`) | ✅ | ✅ | ✅ synthetic; extracted on 162 ReS moves (H3 on 144) | ◐ smoke only; H3 hurts fusion (negative) | Gate H3 by surface compatibility |
| Phase 4: σ models, Bayesian inversion, fusion, abstention (`translation_v2/`) | ✅ | ✅ | ✅ synthetic + harness tests (`test_v2_harness.py`) | ◐ smoke run (see `docs/v2/PHASE4_IMPLEMENTATION.md`) | Formal pre-registered evaluation = Phase 5 |
| Stage D joint segmentation (MobileSAM candidates) | ✅ | ◐ MobileSAM installed, box-prompt smoke IoU 0.89 (boxes from annotations) | — | — | Implement click → candidates → joint selection |
| Phase 5: pre-registered ReS evaluation (E0–E7, E9, E10, E12; strata; protocol B; calibration; latency) | ✅ `docs/v2/PREREGISTRATION.md` | ✅ `experiments/v2/phase5.py` | ✅ harness tests | ✅ `docs/v2/PHASE5_RESULTS.md`: primary E12 − E2 = −0.019 [−0.044, +0.005], not significant | Calibration (Amendment 1): 80 % coverage fixed (0.77), 95 % 0.88; error ranking not fixed (ρ ≈ 0.05); large enlargements; confirmatory data |
| E8 depth-layer reprojection, E11 joint segmentation | ✅ | — | — | not run | Implement (Stage D/E) |
| Dataset enhancement | ✅ `docs/v2/DATASET_PROTOCOL.md` (design, power-based size) | — | — | — | Capture pilot; survey public datasets |
| Phase 6: on-device pipeline (`ondevice/`), cached depth/embedding/horizon, CPU drag preview, saved estimator | ✅ | ✅ | ✅ `test_ondevice.py`, package closure test | ◐ Linux CPU only (drag 6.4 ms p50); **no Apple Silicon numbers** | Run `bash mac-studio.sh benchmark-v2` on the M4 Pro |
| Phase 6: int8 depth, Core ML encoder export | ✅ | ✅ | ◐ Core ML conversion only | ✅ int8 accuracy: E12 +0.015 [−0.000, +0.034] (fp32 kept) | Core ML validation and latency on macOS |
| RANSAC seed robustness | ✅ | ✅ | n/a | ✅ E12 0.243–0.256 over 5 seeds; Phase 5 seed was the most favourable | Deterministic plane extraction |
| Phase 7: manuscript (LaTeX, PDF, Word, Overleaf ZIP, 8 figures in SVG/PDF/PNG) | ✅ | ✅ `paper/v2/` | ✅ compiles (also standalone from the Overleaf ZIP), all citations resolve | n/a | Authors; reprojection and setup figures need `Background_Reprojection.pdf`; journal fit in `docs/v2/JOURNAL_FIT.md` (CVIU after confirmatory data) |
| Manuscript V2.1: IEEE format, error propagation, paired, magnitude and subgroup tables, cost table (modelled on the supplied reference paper) | ✅ | ✅ `paper/v2/` (V2.0 in `paper/v2/archive/`), `experiments/v2/paper_tables.py`, `experiments/v2/model_params.py` | ✅ compiles (also from the Overleaf ZIP); tables regenerate byte-identical (`test_v2_harness.py`); error propagation unit-tested | n/a (descriptive analyses of committed predictions) | Authors; Elsevier template if CVIU is chosen |
| Amendment 2 (external review of V2.1): H23 gate features, identity/continuity d0, pair-split calibration, compression claim moderated | ✅ `docs/v2/PREREGISTRATION.md` (committed before results) | ✅ `translation_v2/`, `experiments/v2/amendment2.py`, refitted `studio_assets/v2_estimator.json` | ✅ H23-gate, identity and refit tests; registered rerun reproduces Phase 5 exactly | ✅ E12 0.2436 (+0.0009 vs registered); identity 0/162; split 95 % coverage 0.95; **one-pixel continuity still fails (137/648)** | Fix other-surface discontinuity (new amendment); Studio integration, CI |
| Amendment 3 (second review): constant-width interval baseline; `extract.py --registered` fixes the Appendix A overwrite | ✅ spec committed before the run | ✅ `experiments/v2/amendment3.py` | ✅ reproduction test; registered file regenerates byte-identical | ✅ **a constant width beats the learned σ̂ in 100/100 assignments** (95 %: 1.79 vs 2.94 log width, coverage 0.957 vs 0.944) | Decide the deployed interval; V3 uncertainty needs an independent signal |
| Phase 8: GitHub integration | ✅ | ✅ all phases on `claude/sweet-newton-g80cpx`; README V2 section, `docs/v2/README.md` index | ✅ outputs regenerated byte-identical; full test suite; package check | n/a | Pull request only if requested |
| Apple M4 Pro measurements | ✅ | — | — | ⛔ | Must run on the user's Mac |
