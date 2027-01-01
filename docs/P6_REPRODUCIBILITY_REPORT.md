# P6 — Reproducibility Report

## 1. Fully Automated Steps
1. Clone `https://github.com/SharathSachin29/SAFE-MedSAM` and copy `.env.example` → `.env`.
2. Create an isolated Python 3.11 environment and run `scripts/setup.sh` (or install `requirements.txt` + CUDA-matched PyTorch).
3. Download official Apache-2.0 `medsam_vit_b.pth` (`375,049,145` B) and cardiac M&Ms V1 release bundle (`31 MB`, 12 folds) via `python scripts/download_weights.py --download-medsam --download-cardiac-v1` (SHA-256 verified automatically).
4. Verify environment (`scripts/check_environment.py`) and checksums (`scripts/verify_checkpoints.py`).
5. Launch via `Start-SAFE-MedSAM-Backend.cmd` (Windows → WSL2) or `bash scripts/start_backend.sh` (Linux/WSL2).

## 2. Manual Step (Redistribution Rights Pending)
- **Prostate V1/V2 checkpoints (`prostate_<SITE>/adapter_best.pth`, `box_locator_<SITE>.pth`):** Not currently hosted on GitHub Releases pending explicit redistribution clearance of SAML-derived trained weights. Authorized users must copy them locally into `PROSTATE_CHECKPOINTS_DIR` (default `./weights/prostate`) and verify with `scripts/verify_checkpoints.py`.
- **Optional dependencies:** `pytest` is listed in `requirements.txt` for running tests directly, though the repo also supports stdlib test execution without modifying existing ML environments.

## 3. Environment Isolation & Zero Hardcoded Paths
- Automated regex scan across `backend/`, `configs/`, `scripts/`, `tests/`, and `docs/` confirmed **`0` hardcoded personal filesystem paths**, **`0` API credentials**, and **`0` private patient IDs**.
- Only public GitHub owner URLs (`SharathSachin29`) and synthetic path-traversal test literals appear.
- All runtime configuration is controlled through relative paths or environment variables (`.env.example`).
