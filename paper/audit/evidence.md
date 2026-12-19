# What has actually been demonstrated

[Original measurements](results/stats.json) · [Mirror check](results/mirror.json) · [Archived stage images](results/) · [Subsequent experiments](../journal/README.md)

**Audit target:** Relocation Studio at commit `dc39f53`. We revisited the implementation, inspected the tests, reran both depth-model variants on the same outdoor photograph, reran the two synthetic benchmarks, exercised the browser and rendered the architecture figure from the fresh outputs. The unit of photographic evidence is one scene. Repeated inference, a mirrored copy and two checkpoints do not increase that count.

[Architecture PNG](relocation-architecture.png) · [Print PDF](relocation-architecture.pdf)

| Status | Check and observed result | What this establishes |
|---|---|---|
| Executed with pretrained weights | Uploaded 500 × 500 dog photograph, box (206,151) to (418,396). MobileSAM returned 20,918 foreground pixels. The cutout's alpha channel equaled the mask. | The instance extraction and export paths ran. No hand-labeled mask was supplied for accuracy scoring. |
| Executed with pretrained weights | Indoor and outdoor DA-2 returned finite, positive, aligned arrays. The outdoor model at source anchor (310,386) and destination (156,443) produced 8.5691 m and 6.1009 m. An independent median calculation from the exported working data reproduced their ratio, 1.40455. | The scale uses the predicted metric array. The real camera-to-object distances were never measured. Indoor-checkpoint execution on this photo tests compatibility only. |
| Executed with pretrained weights | Big-LaMa changed the vacated region. Pixels outside the expanded source hole in the clean plate matched the input exactly. | The hole was filled and the edit was localized. There is no empty-scene photograph against which to judge the synthesized content. |
| Implemented heuristic | The preview and final placement used the same scale. The renderer suppresses object pixels where scene depth is below 0.95 times the target depth. Toggling the optional soft contact ellipse changed 5,649 pixels on this edit. Returning the object to its source anchor reproduced the original image exactly in this case. | The controls, depth comparison and blending ran. Cast-shadow direction, lighting and hidden surfaces are unmeasured. |
| Executed through frontend | Browser QA exercised a sample run, nine enabled stage cards, output inspection, depth-array download, shadow toggle, drag and a separate upload with a hand-drawn box. The moved endpoint produced 1.420×. Repeating the original placement through upload produced 1.405×. | The user workflow runs on this cloud browser. It has no user-study or phone-latency result. |
| Consistency probe | Horizontally mirrored the image, prompt and destination. Re-ran MobileSAM and outdoor depth. The reversed mask had IoU 0.99124 with the original prediction. Scale was 1.40429, a relative change of −0.0187%. | This is agreement with another prediction on the same scene. It supplies no physical ground truth. |
| Synthetic geometry | All four regression tests passed. The 20 ordered moves use one drawn disk, an exact mask and either supplied depth or a manual horizon. Exact depth gave 0.7292% mean diameter error. Lowering the horizon by 10 px gave 11.875%. | The projection and rasterization behave as reported in these fixtures. The 0.73% number cannot be used as a real-world accuracy claim for MobileSAM or DA-2. |
| Emulated decision | Five hand-constructed depth cases compared local sampling, a side-band median and a disagreement rule. The rule emitted ASK in three cases. It accepted two, including one incorrect wide-occluder result (3× versus 1.5×). | ASK is a benchmark output. No user chose a reference surface in those experiments. These five cases characterize failure mechanisms and have no population failure rate. |
| Proposed research | Multi-surface fitting and ranking, calibrated risk estimation, a reference-surface selection UI, paired captures with known contact/depth, baseline comparisons, a user study and target-device measurements. | The proposal and evaluation design exist. Implementation, calibration or external evaluation of these components remains open. |

### Interpretation of the drawing

The attached reference supplied the visual organization: shared estimates, parallel processing branches and a final merge. The actual editor scales an RGBA cutout around a contact anchor and alpha-composites it. Face reconstruction, tri-planes, volumetric rendering, background MPI and Laplacian fusion belong to the reference design. The current editor uses pretrained weights and deterministic editing code; no new model was trained during this audit.

### Reproduction

From the repository root, use the dependencies and weight setup in README.md. Run `python check_studio.py` for the checkpoint-backed API checks, `python -m unittest -v` for the regression tests, `python benchmark_scale.py` for the 20 disk moves, and `python benchmark_support.py` for the five support cases. The API test checks array validity, compositing behavior and model execution. The browser, mirror and pixel-preservation checks described above were additional audit probes.

The first physical validation would use a locked camera, a marked ball at measured source and destination positions and an empty court frame. Compare the edited ball with a real destination photograph for diameter, contact point, visibility and shadow. Multiple independent scenes, held-out evaluation and comparable baselines are needed before generalizing that result.
