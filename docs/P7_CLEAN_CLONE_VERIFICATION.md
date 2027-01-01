# P7 — Fresh GitHub Clean-Clone Verification Report

- **Source:** Fresh `git clone --depth 1 https://github.com/SharathSachin29/SAFE-MedSAM.git`
- **Cloned `HEAD` SHA:** **`2e8454dd60f4c651bbd3aeedb9af25f44cc45cb8`** (`main`)
- **Duration:** `37 s` (including live `uvicorn` server startup & 4 alternating GPU inferences)
- **Temporary Clone Cleanup:** Removed on exit via `trap`.

| Verification Step | Result | Observed Output |
|---|---|---|
| `scripts/check_environment.py` | **PASS** | `10/10` required modules OK; CUDA `True` (`RTX 3050 6GB`, `5,153 / 6,144 MiB` free) |
| `scripts/verify_checkpoints.py` | **PASS** | **`OK=8 MISSING=0 MISMATCH=0`** (authorized local checkpoint paths supplied via env vars) |
| Live `uvicorn` startup (`127.0.0.1:8019`) | **PASS** | `GET /api/health` → `200`, `GET /docs` → `200` |
| Cardiac inference #1 (`LV/MYO/RV`, `M5_TTA`) | **PASS** | `LV: 858, MYO: 686, RV: 866` (`rollback_verified=true`) |
| Prostate inference (`whole_gland`, `B8`, accept) | **PASS** | `5,057` px, `decision=accept` (`rollback_verified=true`) |
| Prostate inference (`whole_gland`, `B8`, reject) | **PASS** | `5,156` px, `decision=reject` (`rollback_verified=true`, exact `B1` fallback) |
| Cardiac inference #2 (`LV/MYO/RV`, `M5_TTA`) | **PASS** | `LV: 858, MYO: 686, RV: 866` (`rollback_verified=true`) |

**Dependency Disclosure:** Real GPU verification used the existing authorized local `medsam_vit_b.pth`, cardiac M&Ms V1, and prostate V1/V2 checkpoints via environment variables, plus the existing read-only `medsam_env`. *(Note: `check_environment.py` reported `3.68 GiB` free at `/tmp`; Windows host `C:` has `27.45 GiB` free.)*
