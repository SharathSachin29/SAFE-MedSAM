# Final Checkpoint Integrity Report (`v1.0.0-backend`)

**Verified At:** 2027-01-01 (release freeze audit)  
**Manifest:** `runtime/audit/ORIGINAL_CHECKPOINT_MANIFEST.json`  
**Result:** **`86 / 86` EXACT SHA-256 MATCH (`0` missing, `0` mismatches)**

| Asset Group | Count | Verification Status | Notes |
|---|---:|---|---|
| Frozen Foundation (`medsam_vit_b.pth`) | `1` | **EXACT MATCH** | `375,049,145` B · SHA-256 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74` |
| Cardiac M&Ms V1 Backup Archive | `1` | **EXACT MATCH** | `safe_medsam_mnms_v1_best_weights_12folds.tar.gz` (`31,237,369` B) |
| Cardiac M&Ms V1 Checkpoints & Summaries (12 folds × 3 seeds) | `66` | **EXACT MATCH** | Locators, `LV`/`MYO`/`RV` adapters, and fold summaries |
| Prostate V1/V2 Checkpoints & Calibrations (6 LOSO sites) | `18` | **EXACT MATCH** | `adapter_best.pth`, `box_locator_*.pth`, `calibration_v2_*.json` |
| **Total Protected Entries** | **`86`** | **`86 / 86 PASS`** | Zero original weights or calibrations modified |

*(No weights, datasets, or patient images are committed to GitHub. Checkpoints are restored locally using `scripts/download_weights.py` / `.env` paths and verified automatically via `scripts/verify_checkpoints.py`.)*
