# P4 — GPU Memory Profile Report

**Device:** NVIDIA GeForce RTX 3050 6 GB Laptop GPU (`6,144 MiB` total VRAM)

| State | Allocated VRAM (MiB) | % of 6 GB |
|---|---:|---:|
| Idle before first request | **`0.00`** | `0.0%` |
| Active cardiac (`MedSAM ViT-B` + `fold_D_seed42` adapters) | **`361.07`** | `5.9%` |
| Active prostate (`MedSAM ViT-B` + `prostate.v2.BIDMC` adapter) | **`359.73`** | `5.9%` |
| Peak during cardiac TTA inference | **`1,581.70`** | `25.7%` |
| Peak across 20 alternating switches (incl. prostate TTA) | **`2,761.73`** | **`45.0%`** |
| After `POST /api/models/unload` (`unload_foundation=true`) | **`0.00`** | `0.0%` |

- **Headroom remaining at peak:** `~3,382 MiB` (`55.0%` free).
- **Memory leak check:** Identical `361.07 MiB` (cardiac) and `359.73 MiB` (prostate) after all 20 switches — **`0.00 MiB` growth**.
