# Standalone vs. Integrated Inference Parity Report

Executed on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`Ubuntu WSL2`, `medsam_env`) using anonymized held-out research samples (no ground-truth masks passed to either model; slice index chosen once identically for both runs).

## 1. Cardiac MRI (`cardiac.mnms.v1.fold_D.seed42`, `M5_TTA`)
- **Sample:** Anonymized held-out Vendor D 4D cine scan (`frame_index=0`, `slice_index=3`)
- **Preprocessing:** Canonical RAS short-axis, `cv2` linear `128×128` locator, GPU bicubic `1024×1024` + FP16 autocast

| Structure | Standalone FG (px) | Integrated FG (px) | Pixel Diff | Dice Agreement | Box Exact Match | Rollback Verified |
|---|---:|---:|---:|---:|---|---|
| **LV** | `858` | `858` | **`0`** | **`1.000000`** | **`True`** (`[136,144,184,191]`) | **`True`** |
| **MYO** | `686` | `686` | **`0`** | **`1.000000`** | **`True`** (`[131,141,186,196]`) | **`True`** |
| **RV** | `866` | `866` | **`0`** | **`1.000000`** | **`True`** (`[114,166,174,216]`) | **`True`** |

- **Native NIfTI export geometry check** (shape, affine `atol=1e-5`, voxel spacing `atol=1e-4`, labels `⊆ {0,1,2,3}`): **`PASS`**

## 2. Prostate MRI (`prostate.v2.BIDMC`, `B8`, `whole_gland`)
- **Sample:** Anonymized held-out `BIDMC` 3D T2w scan (`slice_index=24`)
- **Preprocessing:** Canonical RAS+, `skimage` linear `128×128` locator, `skimage` bicubic `1024×1024` uint8 + FP32 encoder

| Metric | Standalone | Integrated | Match / Diff |
|---|---:|---:|---|
| Bounding Box `[x1,y1,x2,y2]` | `[168, 180, 270, 267]` | `[168, 180, 270, 267]` | **Exact Match** |
| Final FG Pixels | `5,057` | `5,057` | **`0` pixel diff** |
| Dice Agreement | — | — | **`1.000000`** |
| Safety Decision | `accept` | `accept` | **Exact Match** |
| `b8_risk_score` | `0.471564` | `0.471566` | `Δ = 2e-6` (FP GPU reduction variance) |
| Rollback Verified | `True` | `True` | **Exact Match** |

- **Native NIfTI export geometry check** (shape, affine `atol=1e-5`, voxel spacing `atol=1e-4`, labels `⊆ {0,1}`): **`PASS`**

> **Disclosure:** Prediction agreement (`Dice = 1.000000`) measures **software parity** between standalone and integrated implementations — **not** clinical segmentation accuracy.
