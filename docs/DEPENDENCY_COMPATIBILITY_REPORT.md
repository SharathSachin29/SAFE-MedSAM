# Dependency Compatibility Report — SAFE-MedSAM

## 1. Tested Runtime Environment
- **OS:** Ubuntu 26.04.1 LTS (WSL2 on Windows)
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MiB` VRAM, CUDA 13.2/13.3 driver)
- **Python:** `3.11.18` (existing `medsam_env` reused read-only — **zero packages upgraded/downgraded/uninstalled**)
- **Core Packages Verified:**
  - `torch 2.15.0+cu132` (`cuda=True`)
  - `fastapi 0.168.1`
  - `uvicorn 0.56.0`
  - `httpx 0.29.0`
  - `nibabel 5.5.0`
  - `numpy 2.4.6`

## 2. Package Isolation Strategy
Both original standalone repositories used a top-level `src/` package with conflicting module names (`src.models`, `src.adaptation`, `src.preprocessing`). To eliminate `sys.path` hijacking and cross-organ import collisions:
- Clean, self-contained inference engines are packaged under `backend/engines/cardiac/` and `backend/engines/prostate/`.
- Zero imports are made from external standalone `src/` packages.
- Only upstream `segment_anything` (from `MEDSAM_REPO_DIR`) is imported dynamically by `backend/core/gpu_manager.py`.

## 3. Architecture Compatibility for Shared Frozen Backbone
Both engines load the exact same upstream `vit_b` architecture and identical frozen `medsam_vit_b.pth` weights (`375,049,145` B, SHA-256 `34b34b78...`). Frozen parameter integrity (`trainable == 0`, `eval()`) is asserted on load and on every engine switch.

## 4. Note on `pytest`
`pytest` was not preinstalled in the existing working research `medsam_env`. In accordance with the rule not to modify working research environments, `requirements.txt` lists `pytest` for new isolated environments, and all 9/9 unit/guard/rollback tests were executed cleanly via a lightweight stdlib shim without modifying `medsam_env`.
