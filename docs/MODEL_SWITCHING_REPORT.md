# Model Switching & GPU Memory Stability Report

Ten consecutive alternating real-GPU inference requests (`cardiac ↔ prostate`) were executed inside a single backend instance on an **NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MiB` total VRAM)**.

| # | Organ | Model ID | Final FG (px) | Latency (ms) | Switch (ms) | Alloc VRAM (MiB) | Peak VRAM (MiB) | Rollback |
|---:|---|---|---|---:|---:|---:|---:|---|
| 01 | cardiac | `cardiac.mnms.v1.fold_D.seed42` | `LV:858 MYO:686 RV:866` | `1308.48` | `338.8` | `361.07` | `2761.73` | `True` |
| 02 | prostate | `prostate.v2.BIDMC` | `whole_gland:5057` | `3324.26` | `278.3` | `359.73` | `2761.73` | `True` |
| 03 | cardiac | `cardiac.mnms.v1.fold_D.seed42` | `LV:858 MYO:686 RV:866` | `1219.55` | `326.7` | `361.07` | `2761.73` | `True` |
| 04 | prostate | `prostate.v2.BIDMC` | `whole_gland:5057` | `3169.78` | `270.7` | `359.73` | `2761.73` | `True` |
| 05 | cardiac | `cardiac.mnms.v1.fold_D.seed42` | `LV:858 MYO:686 RV:866` | `1308.04` | `350.4` | `361.07` | `2761.73` | `True` |
| 06 | prostate | `prostate.v2.BIDMC` | `whole_gland:5057` | `3206.38` | `323.6` | `359.73` | `2761.73` | `True` |
| 07 | cardiac | `cardiac.mnms.v1.fold_D.seed42` | `LV:858 MYO:686 RV:866` | `1210.57` | `324.6` | `361.07` | `2761.73` | `True` |
| 08 | prostate | `prostate.v2.BIDMC` | `whole_gland:5057` | `3169.20` | `273.0` | `359.73` | `2761.73` | `True` |
| 09 | cardiac | `cardiac.mnms.v1.fold_D.seed42` | `LV:858 MYO:686 RV:866` | `1212.29` | `321.0` | `361.07` | `2761.73` | `True` |
| 10 | prostate | `prostate.v2.BIDMC` | `whole_gland:5057` | `3220.59` | `272.9` | `359.73` | `2761.73` | `True` |

## Findings
- **Zero output drift across 10 alternating switches:** Cardiac `100%` identical (`LV:858, MYO:686, RV:866`); Prostate `100%` identical (`whole_gland:5057`).
- **Zero VRAM accumulation:** Cardiac steady state stayed exact at **`361.07 MiB`**; Prostate steady state stayed exact at **`359.73 MiB`** across all 5 cycles.
- **Peak VRAM:** **`2,761.73 MiB` / `6,144 MiB`** (`~45%` utilization).
- **Full unload verified:** `POST /api/models/unload` with `{"unload_foundation": true}` returned allocated VRAM to **`0.0 MiB`**.
