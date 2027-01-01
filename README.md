# SAFE-MedSAM

**Safety-Aware Label-Free Test-Time Adaptation of MedSAM for Multi-Site Cardiac and Prostate MRI Segmentation**

*Course:* 22AIE213 Machine Learning Capstone · *Team:* 51 (`Amrita Vishwa Vidyapeetham`) · *Status:* **Academic research prototype only — not cleared for clinical use.**

---

## 1. Project Overview

**SAFE-MedSAM** is a unified, software-level FastAPI research backend integrating **two independently trained medical MRI segmentation engines** over a single shared, read-only, frozen **MedSAM ViT-B** foundation backbone (`93,735,472` params, `Apache-2.0`):

1. **Cardiac MRI Engine (`SAFE-MedSAM-MnMs` V1):** Segments **Left Ventricle (`LV`)**, **Myocardium (`MYO`)**, and **Right Ventricle (`RV`)** from 3D/4D short-axis cine NIfTI volumes (`cardiac.mnms.v1.fold_D.seed42` default; all 12 vendor×seed folds registered).
2. **Prostate MRI Engine (`SAFE-MedSAM` V1/V2):** Segments **whole-gland prostate (`whole_gland`)** from 3D T2w NIfTI volumes (`prostate.v2.BIDMC` default, `B8`; all 6 LOSO sites registered).

> **No weights are merged or averaged.** Cardiac and prostate engines maintain completely separate trained adapters, locators, preprocessing pipelines, adaptation hyperparameters, safety mechanisms, and native-space NIfTI export geometry.

---

## 2. Integrated Architecture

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
    P --> PLoc["CoarseProstateUNet (whole_gland) + Residual Adapter + B0-B8 Gate"]
```

### Model Switching Lifecycle (6 GB VRAM Safe)
1. Verify adaptation state rolled back bit-for-bit (`try/finally` + `torch.equal`).
2. Release inactive organ adapters & locators (`unload()` + `gc.collect()` + `torch.cuda.synchronize()` + `torch.cuda.empty_cache()`).
3. Assert frozen MedSAM ViT-B integrity (`trainable == 0`, `eval()`).
4. Verify SHA-256 & byte size of target organ checkpoints and load strictly (`strict=True`).
5. Execute inference under single-flight lock (`BoundedInferenceLock`).

---

## 3. Supported MRI Organs & Modes

| Organ | Default Model ID | Structures | Input Formats | Supported Modes | Default Mode |
|---|---|---|---|---|---|
| `cardiac` | `cardiac.mnms.v1.fold_D.seed42` | `LV`, `MYO`, `RV` | `.nii`, `.nii.gz` (3D/4D) | `M5_TTA`, `M1`, `locator` | `M5_TTA` |
| `prostate` | `prostate.v2.BIDMC` | `whole_gland` | `.nii`, `.nii.gz` (3D) | `B0`–`B8` | `B8` |

Users **must explicitly select** `cardiac` or `prostate` — uploaded NIfTI files are never auto-classified.

---

## 4. Installation & Checkpoint Restoration

Full steps in [QUICKSTART.md](QUICKSTART.md).

```bash
# 1. Clone and configure
git clone https://github.com/SharathSachin29/SAFE-MedSAM.git
cd SAFE-MedSAM
cp .env.example .env

# 2. Setup environment (or point SAFE_MEDSAM_PYTHON at an existing CUDA env)
bash scripts/setup.sh

# 3. Download official MedSAM ViT-B (Apache-2.0, 375 MB) & Cardiac M&Ms V1 bundle (31 MB)
python scripts/download_weights.py --download-medsam --download-cardiac-v1

# 4. Restore authorized Prostate V1/V2 weights into PROSTATE_CHECKPOINTS_DIR
#    (not redistributed on GitHub Releases; see SharathSachin29/prostate-mri)

# 5. Verify SHA-256 checksums
python scripts/verify_checkpoints.py

# 6. Start backend (single worker, lazy GPU loading)
bash scripts/start_backend.sh
```

On Windows, launch via Ubuntu WSL2 with `scripts\Start-SAFE-MedSAM.cmd`.

- Backend API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

---

## 5. Verified Integration & Parity Results (RTX 3050 6 GB)

- **Standalone vs. Integrated Parity (real GPU, anonymized held-out samples):**
  - Cardiac `LV` / `MYO` / `RV` (`M5_TTA`): **Dice agreement `1.000000`**, **`0` pixel diff**, exact box match, native NIfTI geometry verified.
  - Prostate `whole_gland` (`B8`): **Dice agreement `1.000000`**, **`0` pixel diff**, exact box match, safety decision match (`accept == accept`), `b8_risk_score` `Δ = 2e-6`.
- **10 Alternating Model Switches (`cardiac ↔ prostate`):** Zero output drift, flat steady-state VRAM (`361.07 MiB` cardiac / `359.73 MiB` prostate), peak VRAM **`2,761.73 MiB / 6,144 MiB`**, `10/10` rollback verified.
- **Full Unload:** `POST /api/models/unload` (`{"unload_foundation": true}`) dropped allocated VRAM to **`0.0 MiB`**.
- **Warm Latency (incl. switch):** Cardiac `~1.21–1.31 s` · Prostate `~3.17–3.32 s`.
- **Unit, Guard & Failure Suite:** `9/9 PASSED`; live bad-index/cross-organ guards returned HTTP `400`; concurrent requests serialized cleanly (`[200, 200]`).
- **Original Checkpoint Integrity:** `85/85` original files verified before & after testing (`0` mismatches).

Detailed reports: [docs/INTEGRATION_TEST_REPORT.md](docs/INTEGRATION_TEST_REPORT.md), [docs/STANDALONE_VS_INTEGRATED_PARITY.md](docs/STANDALONE_VS_INTEGRATED_PARITY.md), [docs/MODEL_SWITCHING_REPORT.md](docs/MODEL_SWITCHING_REPORT.md), [docs/GPU_MEMORY_REPORT.md](docs/GPU_MEMORY_REPORT.md), [docs/ADAPTATION_ISOLATION_REPORT.md](docs/ADAPTATION_ISOLATION_REPORT.md), [docs/CHECKPOINT_INTEGRITY_REPORT.md](docs/CHECKPOINT_INTEGRITY_REPORT.md).

---

## 6. Upstream Benchmark Summaries (Separate from Live Inference)

- **Cardiac M&Ms V1 (3-seed × 4-vendor LOvO, `N=316`, `SharathSachin29/cardiac-mri`):** `M4/M5` vendor-macro 3D Dice: `LV=0.8800`, `MYO=0.7986`, `RV=0.8547`.
- **Prostate SAML V1/V2 (6-site LOSO, `N=116`, `SharathSachin29/prostate-mri`):** `B8` mean 3D Dice per site: `HK=0.7694`, `BIDMC=0.6314`, `BMC=0.6507`, `I2CVB=0.4441`, `RUNMC=0.7219`, `UCL=0.6102` (oracle-box upper bound `0.9209`).

*Live uploaded scans never report Dice/HD95 without independent ground truth.*

---

## 7. API & Future Frontend Roadmap

- REST API guide & `curl` examples: [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md)
- React / Next.js integration guide: [docs/FRONTEND_INTEGRATION_GUIDE.md](docs/FRONTEND_INTEGRATION_GUIDE.md)
- Planned frontend (not built in this backend phase): unified dashboard, cardiac & prostate NIfTI viewers, slice/temporal-frame sliders, baseline-vs-adapted comparison, safety diagnostics, GPU monitor, and native NIfTI export.

---

## 8. Key Limitations & Disclaimer

See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md). Highlights: research prototype only (not for clinical use), single-slice 2D inference per request, no organ auto-classification, cardiac `M8` omitted online (`30/36` skipped cells), prostate `B8` weak cross-site discrimination (`AUROC 0.5153`), no DICOM support, and raw medical datasets excluded.

---

## 9. Original Repositories & Citations

- Cardiac standalone: [SharathSachin29/cardiac-mri](https://github.com/SharathSachin29/cardiac-mri) (`v1.0.0`)
- Prostate standalone: [SharathSachin29/prostate-mri](https://github.com/SharathSachin29/prostate-mri)
- Upstream MedSAM: [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) (Ma et al., *Nature Communications*, 2024)
- Datasets (not redistributed): M&Ms (Campello et al., *IEEE TMI*, 2021), SAML (`PROMISE12`, `NCI-ISBI 2013`, `I2CVB`), and Prostate158.

Code released under **Apache License 2.0** (see [LICENSE](LICENSE)).
