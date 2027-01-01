# SAFE-MedSAM

**Safety-Aware Label-Free Test-Time Adaptation of MedSAM for Multi-Site Cardiac and Prostate MRI Segmentation**

*Course:* 22AIE213 Machine Learning Capstone · *Team:* 51 (`Amrita Vishwa Vidyapeetham`) · *Status:* **Academic research prototype only — not cleared for clinical use.**

---

## 1. Project Overview

**SAFE-MedSAM** is a unified, offline-capable FastAPI research backend integrating **two independently trained medical MRI segmentation engines** over a single shared, read-only, frozen **MedSAM ViT-B** foundation backbone (`93,735,472` params, `Apache-2.0`):

1. **Cardiac MRI Engine (`SAFE-MedSAM-MnMs` V1):** Segments **Left Ventricle (`LV`)**, **Myocardium (`MYO`)**, and **Right Ventricle (`RV`)** from 3D/4D short-axis cine NIfTI volumes (`cardiac.mnms.v1.fold_D.seed42` default; all 12 vendor×seed folds registered).
2. **Prostate MRI Engine (`SAFE-MedSAM` V1/V2):** Segments **whole-gland prostate (`whole_gland`)** from 3D T2w NIfTI volumes (`prostate.v2.BIDMC` default, P1-corrected `B8`; all 6 LOSO sites registered).

> **No weights are merged or averaged.** Both engines keep completely isolated architectures, trained adapters, locators, preprocessing, adaptation settings, safety mechanisms, and native-space NIfTI export geometry.

---

## 2. Architecture

```mermaid
flowchart TB
    Client["Future React / Next.js Frontend or Swagger /docs"] --> API["Unified FastAPI Gateway (127.0.0.1:8000)"]
    API --> Reg["Strict Model Registry (configs/model_registry.json)"]
    API --> Lock["Single-Flight Bounded Inference Lock"]
    API --> Mgr["ModelManager (Lazy Load & Controlled Organ Switch)"]
    Mgr --> Fdn["Shared Read-Only Frozen MedSAM ViT-B (SHA-256 Verified)"]
    Mgr --> C["Isolated Cardiac Engine (backend/engines/cardiac)"]
    Mgr --> P["Isolated Prostate Engine (backend/engines/prostate)"]
    C --> CLoc["CoarseCardiacUNet (LV/MYO/RV) + 3x Residual Adapter + M5_TTA"]
    P --> PLoc["CoarseProstateUNet (whole_gland) + Residual Adapter + B0-B8 Gate (P1 Fixed)"]
```

---

## 3. Supported Organs, Modes & Offline Execution

| Organ | Default Model ID | Structures | Input Formats | Supported Modes | Default Mode |
|---|---|---|---|---|---|
| `cardiac` | `cardiac.mnms.v1.fold_D.seed42` | `LV`, `MYO`, `RV` | `.nii`, `.nii.gz` (3D/4D) | `M5_TTA`, `M1`, `locator` | `M5_TTA` |
| `prostate` | `prostate.v2.BIDMC` | `whole_gland` | `.nii`, `.nii.gz` (3D) | `B0`–`B8` | `B8` (P1-fixed linear z + `B7`) |

- **100% Local & Offline Verified:** Tested inside an isolated Linux network namespace (`unshare -rn`, outbound blocked, loopback only) — cardiac segmentation, prostate segmentation, model switching, and NIfTI export all **PASS** without internet access ([docs/P6_OFFLINE_INFERENCE_REPORT.md](docs/P6_OFFLINE_INFERENCE_REPORT.md)).
- **Explicit organ selection required:** Uploaded NIfTI volumes are never auto-classified.

---

## 4. Quick Installation & Startup

```bash
git clone https://github.com/SharathSachin29/SAFE-MedSAM.git
cd SAFE-MedSAM
cp .env.example .env
bash scripts/setup.sh

# Download official Apache-2.0 MedSAM ViT-B (375 MB) & Cardiac M&Ms V1 (31 MB)
python scripts/download_weights.py --download-medsam --download-cardiac-v1

# Restore authorized Prostate V1/V2 weights into PROSTATE_CHECKPOINTS_DIR
# (kept local/private pending redistribution review; see docs/P6_CHECKPOINT_RESTORATION_GUIDE.md)

python scripts/verify_checkpoints.py
bash scripts/start_backend.sh
```

On Windows (via Ubuntu WSL2): run `Start-SAFE-MedSAM-Backend.cmd` (stop safely with `Stop-SAFE-MedSAM-Backend.cmd`).  
Local API: `http://127.0.0.1:8000` · Swagger UI: `http://127.0.0.1:8000/docs`.

---

## 5. Verified Integration, P1 Fix & Safety Research Highlights (RTX 3050 6 GB)

- **P1 Prostate `B8` Mathematical Fix (`db034a8`):** Fixed `sigmoid(z)` vs linear z-score threshold bug & restored full `B7` catastrophe guards. Saved `2,184`-slice replay disagreements dropped **`273 → 1`** (`I2CVB_Case14 z=24`, proven B7 area collapse `relative_fg_change=0.9277`; `0` unexplained). `B8` discrimination (`AUROC = 0.5153`) is honestly unchanged.
- **P4 Live GPU Backend Validation:** `19/19` automated/regression tests **PASS**; **`20` alternating switches** (`cardiac ↔ prostate`) with **`0` pixel drift**, **`20/20` exact rollback**, flat peak VRAM **`2,761.73 MiB / 6,144 MiB`**, `0.0 MiB` after unload, concurrent `[200, 200]`, simulated OOM recovery, missing temp checkpoint `503`, and **`85/85` original checkpoint SHA-256 integrity intact** ([docs/P4_FINAL_BACKEND_VALIDATION.md](docs/P4_FINAL_BACKEND_VALIDATION.md)).
- **P2 Cardiac Safety Research (`5,688` saved + `960` RTX 3050 stress-test obs):** `M8` skipped `30/36` cells online; `P2-A..F` hit `AUROC@.005 = 0.76–0.85` yet lose to `M5`/`M9` in the conservative regime (`AUROC`–utility paradox); `param_drift` collapses to `AUROC@.010 = 0.20–0.30` under fixed `(steps, lr)` stress tests.
- **P3 Prostate Safety Research (`2,184` slices, 5 outer LOSO sites + live GPU probe):** `B7 + EntDelta` (`post - pre`, opposite sign to cardiac!) reached exploratory `AUROC = 0.5729` (gain `+0.001846` vs `B8` `+0.001382`), but remains unstable across sites (`BMC 0.4899`); live FP32 vs FP16 caused only `3–12` px diff (`0/4` flips).
- **P5 Publication-Quality Figures:** 15 figures (`300 DPI PNG + PDF + SVG`) in [docs/figures/](docs/figures/) + [docs/P5_FINAL_METRICS.csv](docs/P5_FINAL_METRICS.csv) + [docs/P5_BASELINE_COMPLIANCE_MATRIX.md](docs/P5_BASELINE_COMPLIANCE_MATRIX.md).

---

## 6. Upstream Verified Benchmarks (Separate from Live Inference)

- **Cardiac M&Ms V1 (`3`-seed × `4`-vendor LOVO, `N=316`, [cardiac-mri](https://github.com/SharathSachin29/cardiac-mri)):** `M5` vendor-macro 3D Dice: `LV = 0.8800`, `MYO = 0.7986`, `RV = 0.8547` (vs `M0` zero-shot `MYO = 0.4857`, `M12` nnU-Net 2D `50ep` `LV=0.8951 / MYO=0.8161 / RV=0.8546`).
- **Prostate SAML V1/V2 (`5`-site outer LOSO `n=104`, `HK` exploratory, [prostate-mri](https://github.com/SharathSachin29/prostate-mri)):** `B8` 5-site macro Dice `0.6117` (`104`-pt wt `0.6262`, `HD95 = 33.39 mm`), `DecoderFT` 6-site macro `0.6909`, `nnU-Net 2D 100ep` `0.8251`, oracle GT-box diagnostic `0.9209`. External blind test `prostate158_test_001` (`n=1`): `B1 = 0.6735`, `B8 = 0.6679`, `nnU-Net 2D = 0.5999`.

---

## 7. Documentation Index
- [QUICKSTART.md](QUICKSTART.md) · [CHANGELOG.md](CHANGELOG.md) · [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) · [docs/FRONTEND_INTEGRATION_GUIDE.md](docs/FRONTEND_INTEGRATION_GUIDE.md) · [docs/MODEL_INVENTORY.md](docs/MODEL_INVENTORY.md) · [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)
- **P1–P6 Reports:** `docs/P1_*` · `docs/P4_*` · `docs/P5_*` · `docs/P6_*` (P2 & P3 full research artifacts live in sibling `SAFE-MedSAM-Safety-Audit`).
- **Final Report:** [SAFE_MEDSAM_BACKEND_FINAL_REPORT.md](SAFE_MEDSAM_BACKEND_FINAL_REPORT.md).

## 8. Limitations & Attribution
Research prototype only — **not** for clinical diagnosis. Single-slice 2D API, no DICOM, no auto organ classifier, prostate weights kept local/private, weak `B8` harm discrimination (`AUROC 0.5153`), `HK` missing per-slice logs (`5`-site slice replay only).  
Original repos: [SharathSachin29/cardiac-mri](https://github.com/SharathSachin29/cardiac-mri) · [SharathSachin29/prostate-mri](https://github.com/SharathSachin29/prostate-mri) · [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) (Ma et al., *Nature Communications*, 2024).  
Code licensed under **Apache License 2.0** ([LICENSE](LICENSE)).
