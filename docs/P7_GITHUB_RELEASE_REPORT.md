# P7 — GitHub Publication & Release Report

- **Repository:** `https://github.com/SharathSachin29/SAFE-MedSAM`
- **Pull Request:** `https://github.com/SharathSachin29/SAFE-MedSAM/pull/1` (**MERGED**)
- **Feature Branch Preserved:** `development/safe-medsam-backend-v2` (`2a4720906b5e430d62dda200067a7510e86a46a6`)
- **P1 Fix Commit Preserved in History:** `fix/prostate-b8-linear-threshold` (`db034a8`)
- **Merged `main` Commit SHA:** **`2e8454dd60f4c651bbd3aeedb9af25f44cc45cb8`**
- **Standalone Repositories Touched:** **None** (`SharathSachin29/cardiac-mri` and `SharathSachin29/prostate-mri` untouched)

## Staged-File Security & Hygiene Audit
- **Files added/updated in PR #1:** `70` files (code, configs, docs, OpenAPI JSON, fixed Windows launchers, 15 publication-quality figures × PNG/PDF/SVG).
- **Excluded (verified absent):** Patient MRI images, raw medical datasets, private patient identifiers, restricted model weights (`.pth`/`.pt`/`.safetensors`/`.ckpt`), `.env` files, API credentials, personal filesystem paths, Python virtual environments, embedding caches, and `runtime/` outputs.
- **Regex scan result:** `0` secrets, `0` hardcoded personal paths, `0` private patient IDs.
- **Prostate weight redistribution:** Kept local/private pending redistribution review; restoration instructions documented in `docs/P6_CHECKPOINT_RESTORATION_GUIDE.md`.
