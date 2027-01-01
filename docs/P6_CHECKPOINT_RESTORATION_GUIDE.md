# P6 — Checkpoint Restoration Guide

| Asset | Size | SHA-256 | Restoration Method | Redistribution Status |
|---|---:|---|---|---|
| `medsam_vit_b.pth` | `375,049,145` B | `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74` | `python scripts/download_weights.py --download-medsam` | **Official Apache-2.0** (Zenodo / `bowang-lab/MedSAM`) |
| Cardiac M&Ms V1 (12 folds) | `~31 MB` tar.gz | `4ae35bb1ed40cbe96ebd0b1b1860ddc088da78932192a3d5e9785f9c65b91469` | `python scripts/download_weights.py --download-cardiac-v1` | **Authorized GitHub Release** (`SharathSachin29/cardiac-mri` `v1.0.0`) |
| Prostate V1/V2 (`6` sites) | per-site `.pth` | Verified via `configs/model_registry.json` | Copy authorized local checkpoints to `./weights/prostate/prostate_<SITE>/` | **Local / Private** (pending SAML-derived redistribution review) |
| Prostate V2 calibration JSONs (`6` sites) | `< 10 KB` each | Verified via `configs/model_registry.json` | Included in repo (`configs/calibration_v2/`) | **Included** (aggregate stats + public SAML IDs only) |

## Verification Command
```bash
python scripts/verify_checkpoints.py          # Verify defaults (8/8 files)
python scripts/verify_checkpoints.py --all    # Verify all 18 registered models
```

## Windows Launcher Check
- `Start-SAFE-MedSAM-Backend.cmd` delegates safely to `scripts/win_launch_backend.sh` (LF line endings, zero inline bash escaping issues, fixed `%SCRIPT_DIR%.` repo root resolution).
- `Stop-SAFE-MedSAM-Backend.cmd` verifies PID command line matches `backend.main:app` before terminating, preventing accidental termination of unrelated processes.
