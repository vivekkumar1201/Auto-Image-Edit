# Journal suitability (V2 manuscript, draft of 19 December 2026)

This assessment rests on the manuscript's evidence and on each journal's general scope as publicly described. It
does not use acceptance rates, impact factors or review times, which were not verified here. Check each journal's
current author guidelines (length, double-blind policy, data-sharing rules) before submitting.

## What the manuscript can claim today

* **Strong:** a clear formulation with identifiability and line-equivalence statements (unit-tested); an error
  analysis on real photos; an unusually rigorous evaluation (pre-registration, pair-grouped CIs, nested selection,
  seed robustness, protocol separation); fully reproducible code and per-move outputs.
* **Weak:**
  * the primary comparison is not significant;
  * only one small development benchmark (162 moves);
  * annotated masks only, and no rendering or user study;
  * uncertainty that does not rank errors;
  * no Apple Silicon measurement.

## Venues

| Journal | Scope fit | Readiness now | What would be needed |
|---|---|---|---|
| **IEEE Transactions on Image Processing** | Medium: image editing and estimation methods | **Not ready.** TIP expects a method that clearly beats strong baselines; ours does not significantly. | Significant gains on a powered, independent dataset; rendering results; comparison with generative editors given our scale |
| **IEEE Transactions on Multimedia** | Medium–high: interactive editing, on-device systems | Not ready | Device measurements on the target laptop; Stage D/E implemented; a user study of edit quality |
| **Pattern Recognition** | Medium: estimation, uncertainty, evaluation methodology | Borderline as a methodology and negative-result paper | Reframe around compression analysis, calibration and evaluation; a second dataset |
| **Computer Vision and Image Understanding** | **High:** single-view geometry, metrology, analysis papers | **Closest fit**, after confirmatory data | The new measured capture (≥ 570 moves for Δ = 0.02) under the frozen plan; a deterministic plane-extraction variant |

## Recommendation

1. Do not submit the ReS-only version to TIP or TMM.
2. Collect the measured dataset (`DATASET_PROTOCOL.md`) and run the frozen analysis plan unchanged.
3. Target **CVIU** first, framed as *formulation + error analysis + rigorous evaluation*. If the confirmatory
   results are positive and Stage D/E is done, upgrade to TIP/TMM.
4. A workshop or short paper on the compression analysis and the negative calibration result is feasible now.
