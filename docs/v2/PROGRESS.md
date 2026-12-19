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
| Phases 6–8 | ✅ | — | — | — | Phase 6 needs the user's Mac |
| Apple M4 Pro measurements | ✅ | — | — | ⛔ | Must run on the user's Mac |
