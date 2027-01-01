# P12 — Separate Proposed Training Plan (NOT Executed — Requires Authorization)

No segmentation or locator retraining was executed in P8–P12. If authorized separately:

1. **Priority 1 — Upgraded 2.5D Prostate ROI Locator (`256×256`):**
   - Replace `128×128` 2D `CoarseProstateUNet` with 3-slice (`[z-1, z, z+1]`) 2.5D U-Net + Dice/BCE/focal loss + slice-continuity post-processing.
   - Expected benefit: Target closing part of the `~0.30` Dice gap between automatic (`~0.62`) and oracle (`0.9209–0.9446`).
   - Estimated compute: `~2–4 hours` for `6` LOSO folds on RTX 3050 6 GB (`< 200 MB` checkpoints).
2. **Priority 2 — Full-Budget `nnU-Net v2` (`1,000` ep, `5`-fold, `2D+3D`, `3` seeds):**
   - Required strictly for valid `±2%` published baseline reproduction (`Full et al. 2020`).
   - Estimated compute: `~40–70 hours` on RTX 3050 (NOT recommended on laptop); `~4–8 hours` on cloud A100/RTX 4090.
3. **Priority 3 — Multi-Case External Validation (`Prostate158` + `ACDC`/`M&Ms-2`, inference-only):**
   - **Zero training required**; `~15–20 min` each on RTX 3050 once datasets are downloaded.
