# Model Inventory — SAFE-MedSAM Integrated Backend

Machine-readable sanitized registry: [`configs/model_registry.json`](../configs/model_registry.json) (**18 trained models**: 12 cardiac + 6 prostate).

## 1. Shared Frozen Foundation Backbone
- **Model:** MedSAM ViT-B (`medsam_vit_b.pth`, `Apache-2.0`)
- **Parameters:** `93,735,472` (strictly frozen, `requires_grad=False`, `eval()`)
- **Size:** `375,049,145` bytes
- **SHA-256:** `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`

## 2. Cardiac MRI Models (`SAFE-MedSAM-MnMs` V1 — `LV`, `MYO`, `RV`)
- **Default:** `cardiac.mnms.v1.fold_D.seed42`
- **All registered folds:** `cardiac.mnms.v1.fold_{A,B,C,D}.seed{42,123,2026}` (12 folds)
- **Architecture:** `CoarseCardiacUNet(1→3, 482,483 params)` + `3× ResidualBottleneckAdapter(256→64→256, 70,208 params each)` over frozen MedSAM ViT-B
- **Modes:** `M5_TTA` (default), `M1`, `locator`
- **Safety:** Hard catastrophic guards + zero-parameter signals (`prompt_stability`, `area_change`, `mask_disagreement`, `post_entropy`, `param_drift`). Learned `M8` logistic gate omitted online due to cross-vendor skip behavior (`30/36` cells).
- **Verified Checkpoints:** `60/60` files matched SHA-256 manifest (`0` mismatches).

## 3. Prostate MRI Models (`SAFE-MedSAM` V1/V2 — `whole_gland`)
- **Default:** `prostate.v2.BIDMC` (mode `B8`)
- **All registered sites:** `prostate.v2.{BIDMC,BMC,HK,I2CVB,RUNMC,UCL}` (`HK` marked exploratory)
- **Architecture:** `CoarseProstateUNet(1→1, 482,449 params)` + `ResidualBottleneckAdapter(256→64→256, 70,208 params)` over frozen MedSAM ViT-B + `calibration_v2_<SITE>.json`
- **Modes:** `B0`, `B1`, `B2`, `B3`, `B4`, `B5`, `B6`, `B7`, `B8` (default `B8`)
- **Verified Checkpoints:** `18/18` V1/V2 files + `6/6` V3 audit files matched SHA-256 manifest (`0` mismatches).

## 4. Excluded Experimental / Untrained Variants
- **Prostate V3 (`v3-003`):** Experimental (`BIDMC`, `HK` only); not registered for default API serving.
- **Prostate V4:** Untrained CPU-only code; excluded.
- **Cardiac M&Ms V2:** Diagnostic/CPU-only (GPU Phases C–E not executed); excluded.
- **Legacy Sunnybrook Cardiac:** `LV`/`MYO` only (no `RV`); excluded.
