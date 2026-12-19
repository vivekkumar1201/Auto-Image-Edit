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
| Phases 4–8 | ✅ | — | — | — | Phase 4 next: hypotheses H1/H2_k/H3, σ models, fusion (8), abstention |
| Apple M4 Pro measurements | ✅ | — | — | ⛔ | Must run on the user's Mac |
