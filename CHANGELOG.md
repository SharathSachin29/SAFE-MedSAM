# Changelog — SAFE-MedSAM

## `v2.0.0-backend` (`development/safe-medsam-backend-v2`)
### Fixed
- **P1 — Prostate `B8` Linear Z-Score Threshold Fix (`db034a8`):** Replaced erroneous `sigmoid(z)` vs linear z-score threshold comparison with the original standalone strict `z > risk_threshold` check; restored full `B7` catastrophe protection guards (`area_collapse`, `fg_expansion`, `post_fg >= 0.99`, invalid/non-finite adapter params & features); exposed `b8_risk_display_sigmoid` separately as an uncalibrated display value. Replay disagreements across `2,184` slices dropped from **`273` → `1`** (`I2CVB_Case14 z=24`, confirmed B7 area collapse in saved CSV; `0` unexplained).
- **Windows Launcher Fix (`Start-SAFE-MedSAM-Backend.cmd`):** Fixed repo root resolution (`%SCRIPT_DIR%.`) and moved WSL startup logic into `scripts/win_launch_backend.sh` (LF line endings) to eliminate inline escaping bugs.

### Added
- **P2 Cardiac Safety Research (`SAFE-MedSAM-Safety-Audit/P2-Cardiac`):** Pre-registered SHA-256-hashed protocol; evaluated `P2-A`..`P2-F` on `5,688` saved obs (`N=316` patients) + `960` RTX 3050 GPU stress-test obs (`peak 1,625.47 MiB`, `100%` rollback). Confirmed `param_drift` collapse (`AUROC 0.20–0.30`) and conservative-regime AUROC–utility paradox.
- **P3 Prostate Safety Research (`SAFE-MedSAM-Safety-Audit/P3-Prostate`):** Pre-registered SHA-256-hashed protocol; evaluated `2,184` slices across 5 outer LOSO folds (`HK` missing per-slice CSV disclosed); live FP32 vs FP16 probe (`0/4` flips, `3–12` px diff) + `I2CVB_Case14 z=24` resolution.
- **P4 Comprehensive Validation:** `19/19` unit/regression tests, `20` alternating GPU model switches (zero drift, flat `2,761.73 MiB` peak), concurrent requests, simulated OOM recovery, missing temp checkpoint (`503`), native NIfTI geometry, and `85/85` original checkpoint SHA-256 integrity check.
- **P5 Statistical Validation & Figures:** Compliance matrix, ablation study, negative-transfer analysis, failure-case analysis, `P5_FINAL_METRICS.csv`, and **15 publication-quality figures** (`docs/figures/fig01`–`fig15`, 300 DPI PNG + PDF + SVG).
- **P6 Offline & Portability:** Genuine Linux `unshare -rn` network-namespace isolated offline GPU inference test (**PASS**), dependency audit, checkpoint restoration guide, and path-portability scan.

## `v1.0.0-backend` (`main` @ `7fbde79`)
- Initial dual-organ FastAPI backend integrating `SAFE-MedSAM-MnMs` V1 (`LV/MYO/RV`) and `SAFE-MedSAM` V1/V2 (`whole_gland`) over a single shared frozen MedSAM ViT-B backbone.
