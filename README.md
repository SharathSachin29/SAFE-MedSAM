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

## 5. Verified Integration, P1 Fix & P8–P12 Research Highlights (RTX 3050 6 GB)

- **P8 Prostate Localization Breakthrough (Zero Retraining, 6 Sites, `n=116` pts):**
  - **`L3` (largest connected component, single-slice):** Jumps 6-site macro 3D Dice **`0.6284 → 0.6956` (`+6.72 pp` macro / `+7.71 pp` pt-wt)** and cuts HD95 **`33.17 → 27.32 mm`** (opt-in `largest_cc=True` helper added; default `L0` preserved for P1–P7 parity).
  - **`L5` (`L3` + volume gap≤2 interpolation):** Reaches **`0.7071` (`+8.77 pp` pt-wt)**, slashing HD95 **`33.17 → 20.78 mm` (`-12.39 mm`)** and lifting worst site `I2CVB` **`0.4398 → 0.6158` (`+17.60 pp`)**.
  - Quantified `pad=12` vs `pad=4` oracle penalty (**`-5.00 pp`**: `Oracle_pad4_B1 = 0.9391` vs `Oracle_pad12_B1 = 0.8891`).
- **P9 Benefit-Aware Expected-Gain Safety (Strictly Source-Only):** `S3_Ridge` / `S7_Ridge_PlusGuard` flipped cardiac C1 `excess_vs_m9` from `-0.00027 → +0.000138` and **beat `Always_Accept` in `16/16` cardiac C2 stress-test vendor-regime cells** (`Huber ρ = +0.3440`, `p = 4.52e-8` at `5, 5e-4`). Failed OOD on prostate (`R² = -0.0943`).
- **P1 Prostate `B8` Fix (`db034a8`):** Linear z-score + full `B7` catastrophe guard; replay disagreements dropped **`273 → 1`** (`0` unexplained; `AUROC = 0.5153` unchanged).
- **P12 / P4 Live GPU Backend Validation:** `22/22` automated/regression tests **PASS**; **`20` alternating switches** (`cardiac ↔ prostate`) with **`0` px drift**, **`20/20` rollback**, flat peak VRAM **`2,761.73 MiB / 6,144 MiB`**, `unshare -rn` offline GPU test **PASS**, and **`85/85` original checkpoint SHA-256 intact**.
- **22 Publication-Quality Figures (`docs/figures/fig01`–`fig22`, 300 DPI PNG + PDF + SVG):** Covers Dice, HD95, adaptation gain, NT, AUROC/AUPRC, risk-coverage, vendor/site generalization, ablations, VRAM, FP32/FP16 sensitivity, P8 localization diagnostics, and P9 expected-gain wins.
- **Full Summary & Academic Audit:** [docs/P12_CONSOLIDATED_RESEARCH_SUMMARY.md](docs/P12_CONSOLIDATED_RESEARCH_SUMMARY.md) · [docs/P12_CANDIDATE_CLASSIFICATION.md](docs/P12_CANDIDATE_CLASSIFICATION.md) · [docs/P12_PROPOSED_RETRAINING_PLAN.md](docs/P12_PROPOSED_RETRAINING_PLAN.md) · [SAFE_MEDSAM_P8_P12_FINAL_REPORT.md](SAFE_MEDSAM_P8_P12_FINAL_REPORT.md).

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
