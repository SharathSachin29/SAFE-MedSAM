# Source Audit Report — SAFE-MedSAM Integration

## 1. Audited Source Projects (Read-Only)

| Domain | Source Project | Git Commit / Status | Role in Integration |
|---|---|---|---|
| Cardiac MRI | `SAFE-MedSAM-MnMs` (`SharathSachin29/cardiac-mri`) | `9320f92` (`v1.0.0`, 36/36 3-seed runs) | **SELECTED** (supports `LV`, `MYO`, `RV`; validated 4-vendor LOvO) |
| Cardiac MRI (Backup) | `SAFE-MedSAM-MnMs-BACKUP-V1` | Archive tar + 60 files | Verified backup (`all_backed_up=True`, `tar_ok=True`) |
| Cardiac MRI (V2) | `SAFE-MedSAM-MnMs-V2` | Diagnostic/CPU-only | Excluded as default (Phases C–E not executed on GPU) |
| Cardiac MRI (Legacy) | `SAFE-MedSAM-Unified` (Sunnybrook) | Prototype | **EXCLUDED** for cardiac (`LV`/`MYO` only, zero `RV` labels) |
| Prostate MRI | `SAFE-MedSAM` & `prostate-mri-release` (`SharathSachin29/prostate-mri`) | `57dd648` (`v1_v2_frozen`) | **SELECTED** (6-site LOSO, `B0–B8`, `whole_gland`) |
| Prostate MRI (V3) | `SAFE-MedSAM-V3-Corrected` (`v3-003`) | Experimental (2 sites only) | Preserved untouched; **NOT promoted** to default |
| Gateway Prototype | Prototype `gateway.py` / `launch.py` | Reference only | Reviewed for health/switching design; replaced with unified FastAPI backend |
| Foundation | `bowang-lab/MedSAM` (`medsam_vit_b.pth`) | Read-only (`Apache-2.0`) | Shared read-only frozen backbone (`375,049,145` B) |

## 2. Key Selection Decisions
- **Cardiac default:** `cardiac.mnms.v1.fold_D.seed42` — fixed demonstration fold (not selected by held-out Dice). All 12 trained vendor×seed folds (`A/B/C/D × 42/123/2026`) are registered.
- **Prostate default:** `prostate.v2.BIDMC` (`B8`, `whole_gland`) — first outer LOSO fold alphabetically, excluding exploratory site `HK`. All 6 trained LOSO sites are registered.
- **No weight merging:** Independent cardiac (`adapter_{LV,MYO,RV}_best.pth`, 3-channel locator) and prostate (`adapter_best.pth`, 1-channel locator, site calibration JSON) weights are never averaged or combined.
- **Original projects untouched:** Zero writes occurred inside any source repository or checkpoint folder.
