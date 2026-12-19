# Phase 1 — Repository and manuscript audit (V2)

Date: 2026-12-19 · Branch: `claude/sweet-newton-g80cpx` · Base commit: `473b773`

## 0. Inputs actually available

| Input | Status |
|---|---|
| Repository (`main`/`work`, `473b773`) | Available, audited |
| `auto_background_edit.pdf` — *Depth-Layered Size Translation* (17 pp.) | Received mid-session, read in full |
| `Background_Reprojection.pdf` (earlier compression framework, ref. [6]) | **Not received** |
| `size-translation-and-click-ranker.patch` | **Not received**; not on any remote branch (`main`, `work`, `m4-local-studio`) |

Consequently `selection.py`, `experiments/selection/`, `experiments/layers/`, `experiments/benchmark/` and
`paper/size-translation/` do not exist here. Every claim below is restricted to code and released result files
that are present. Results that depend on the patch (ranked click masks, MPI snapping, visibility rules,
restoration, depth-model comparison) are **unverified**.

## 1. Test and verifier status

* `python -m pytest`: 14/14 existing tests pass (17/17 with the two new audit tests).
* `experiments/translation/verify.py`: verifies 3,888 photographic rows, 3,888 direction rows, 22,000 synthetic rows.
* `downloads/package.py --check`: both archives match their sources.
* No model inference was run in Phase 1; all reproduction below is from released per-move rows.
  *Correction (Phase 2):* an earlier draft said checkpoints come from Hugging Face and were unreachable. They are
  downloaded from GitHub (`studio_models.py`), which is reachable, so model re-inference is possible here.

## 2. Independent reproduction of the 58-move foreground table

Script: `experiments/audit_v2/reproduce_foreground.py` (reads only checked-in CSVs; seed 0; 10,000 cluster
bootstrap resamples by ReS pair). Output: `experiments/audit_v2/results/foreground_audit.json`.
Group = annotated width ratio > 1.1 (no predicted mask enters grouping: 0 mismatches across all selections).

| Method | Median APE | Mean APE | ≤10% | ≤20% | Mean 95% CI | Median 95% CI | Source rows |
|---|---:|---:|---:|---:|---|---|---|
| Fixed size | 25.46 | 27.35 | 0 | 24 | [23.49, 31.65] | [18.08, 27.78] | scale/moves `fixed` |
| Raw depth ratio (Eq. 2, symmetric patches) | 16.12 | 22.46 | 16 | 35 | [18.13, 27.20] | [12.14, 20.76] | `symmetric` |
| Cursor depth, fixed fallback | 15.87 | 22.25 | 15 | 37 | [18.00, 26.89] | [14.17, 19.99] | `cursor_or_fixed` |
| Fitted depth alone | 14.61 | 20.63 | 20 | 35 | [16.04, 25.61] | [11.43, 20.50] | `depth_fit` |
| Depth + drag (Eq. 7) | 15.24 | 22.52 | 14 | 35 | [17.80, 27.69] | [12.65, 20.92] | `combined` |
| Foreground-conditioned* | 10.77 | 17.08 | 28 | 43 | [12.76, 22.07] | [7.12, 15.08] | translation/foreground `conditioned` |
| Training-set growth prior* | 9.63 | 15.43 | 30 | 46 | [11.63, 19.76] | [8.15, 11.88] | `median_growth` |

\* Assume foreground intent is given. All six rows quoted in the V2 brief reproduce **exactly**.
The "raw depth ratio" row is the *symmetric* rule, not the cursor rule (which gives 15.87/22.25/15).
The 58 moves come from 58 distinct pairs, so the pair bootstrap equals a case bootstrap here.

Paired contrast, conditioned − prior, mean APE: **+1.66 points, 95% CI [−2.20, 5.88]**: no detectable difference.

The supplied-mask columns of manuscript Tables 3 and 5 (all 162 moves and the three direction groups) also
reproduce exactly from `experiments/scale/results/moves.csv`
(`experiments/audit_v2/check_manuscript_tables.py` → `results/manuscript_tables.csv`).
The ranked-click columns of Table 5 and Tables 4, 6–12 need the patch.

## 3. Why large enlargements fail and why a constant prior is competitive

Stratified by annotated growth (`results/foreground_audit.json`, `results/signed_bias.txt`):

| Stratum | n | Median true growth | Raw ratio median/mean | Depth+drag | Conditioned | Growth prior |
|---|---:|---:|---|---|---|---|
| 1.1–1.5× | 45 | 1.23 | 14.82 / 18.27 | 14.07 / 18.31 | 9.07 / 12.59 | **8.21 / 7.97** |
| > 1.5× | 13 | 2.11 | 45.06 / 36.04 | 41.56 / 37.06 | **30.54 / 32.62** | 41.69 / 41.24 |

Findings:

1. **The growth prior is effectively a constant.** Across folds it predicts 1.208–1.249× (median 1.232), essentially
   the median true growth of the moderate stratum, which contains 78% of the group. Its advantage comes from the
   label distribution, not from geometry. The "grow" group is selected on the true ratio > 1.1, so a constant
   tuned to that group benefits from outcome-conditioned selection. Any V2 claim must beat it **per stratum** and
   under an intent protocol that does not condition on the outcome.
2. **Every method under-enlarges large moves.** Mean signed log error on > 1.5×: raw ratio −0.48 (85% under),
   depth-only fit −0.56 (100% under), depth+drag −0.54 (100% under), conditioned −0.46, prior −0.59.
   The raw depth ratio already recovers only ≈ e^−0.48 ≈ 0.62 of the needed growth on these cases.
3. **The calibration exponent amplifies this.** On the grow set the OLS slope of log true growth on log raw depth
   ratio is 0.43 (r = 0.42). A fitted a ≈ 0.57 < 1 is the expected errors-in-variables attenuation: noisy depth
   ratios shrink the slope toward 0. Shrinkage lowers mean error on the bulk of moderate moves and systematically
   under-sizes the rare large ones. A global log-linear calibration cannot fix both; a V2 estimator needs a
   per-move reliability term, so that it shrinks only when the depth evidence is unreliable.
4. **Drag calibration does not help foreground moves.** Fitted depth-only beats depth+drag on median (14.61 vs 15.24),
   mean (20.63 vs 22.52) and hits (20 vs 14). The raw symmetric ratio also has more hits (16 vs 14). The manuscript
   headlines the drag rule for this group and omits the depth-only row (defect 8).

## 4. Status of the eight listed defects

| # | Defect | Status in this checkout |
|---|---|---|
| 1 | Mac package omits selection files | Not present on this branch (package matches the studio's import closure). The defect is in the patch. **Guard added**: `test_packaging.py` follows `studio.py`'s local imports and referenced JSON weights and fails if any are unpackaged. Mutation-checked. |
| 2 | Architecture figure shows annotated mask as predicted | Needs figure sources from the patch / `paper/size-translation/`. Pending. |
| 3 | Direction groups depend on predicted mask widths | Released translation CSVs and manuscript Table 3 use annotated widths (0 mismatches; Table 3 reproduces from annotated widths). Any patch script that groups by predicted widths still needs checking. `test_audit_reproduction.py` pins annotated grouping. |
| 4 | Manuscript describes per-plane compositing; code blurs one occlusion mask | Needs `experiments/layers`. Pending. |
| 5 | Log-depth quantisation bounds lack clipping | Needs `experiments/layers`. Pending. |
| 6 | Width accuracy can report success when segmentation fails | Needs per-move selection IoU (patch). Planned metric: joint success = width hit ∧ mask IoU ≥ 0.5. |
| 7 | Repeated computation in candidate feature extraction | Needs `selection.py`. Pending. |
| 8 | Fitted depth-only baseline missing from foreground comparisons | **Added** to the audit table above; must enter manuscript Table 3. |

## 5. Manuscript (`auto_background_edit.pdf`) observations

* Traceability: Table 2 cites `experiments/layers` and `experiments/selection`, which are not in the public repository.
* Table 3's "Depth ratio, Eq. 2" is the symmetric two-patch rule. Label it as such, since Table 5 lists a separate cursor rule.
* The Table 3 toward-camera group should add the depth-only row and the stratified (≤1.5× / >1.5×) breakdown with CIs.
* Table 9 reports no intervals, and several perturbations *improve* on the clean condition (e.g. 10% per-pixel noise:
  30.27%, 57 hits). Differences of this size are within resampling noise and should not be interpreted.
* The systematic under-enlargement of large moves (§3 above) is not discussed; it is the main V2 research gap.
* References [6] and [7] are unpublished; a journal submission needs them available (preprint) or summarised.
  Ref. [14] (PhyEdit, arXiv:2604.07230) and all other citations will be checked against primary sources in Phase 2.

## 6. Implications for the V2 hypothesis (input to Phase 3)

The data point to one testable hypothesis. Foreground-move error is dominated by (i) systematic under-estimation
of large depth ratios and (ii) a global shrinkage that cannot tell reliable from unreliable depth evidence.
A per-move reliability-weighted estimator should shrink toward a prior only when depth evidence is weak:
log ŝ = w(x)·log s_geom + (1−w(x))·log s_prior, with w learned from plane residuals, strip agreement,
depth-edge proximity and contact visibility. It should reduce > 1.5× error without losing the moderate-stratum
gains. Falsification test: compare per stratum against the constant prior and the depth-only fit, with paired
CIs, under pair-grouped nested CV.
With n = 13 large moves, ReS alone cannot establish this. A newly captured dataset (Phase 5, §9 of the brief)
is required for a defensible claim.
