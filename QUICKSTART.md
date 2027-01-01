# SAFE-MedSAM Integrated Backend — Quick Start

> **Research Disclaimer:** Academic research prototype only — **not** cleared for clinical diagnosis or treatment.

## 1. Prerequisites

- Python 3.10 or 3.11 (Ubuntu / WSL2 recommended for CUDA)
- NVIDIA GPU with **≥ 4–6 GB VRAM** (CPU fallback supported for API smoke tests)
- Upstream MedSAM checkout (`bowang-lab/MedSAM`) and `medsam_vit_b.pth` (`375,049,145` bytes, Apache-2.0)

## 2. Environment Setup

If you already have a working PyTorch/CUDA environment, **do not reinstall PyTorch** — point `SAFE_MEDSAM_PYTHON` to it.

```bash
# Option A: Create an isolated venv (new machines)
bash scripts/setup.sh

# Option B: Reuse an existing working environment
export SAFE_MEDSAM_PYTHON=/path/to/your/medsam_env/bin/python
$SAFE_MEDSAM_PYTHON scripts/check_environment.py
```

## 3. Configure Paths & Restore Authorized Checkpoints

```bash
cp .env.example .env
# Edit .env to set MEDSAM_REPO_DIR, MEDSAM_CKPT_PATH, CARDIAC_CHECKPOINTS_DIR, PROSTATE_CHECKPOINTS_DIR
```

Download official MedSAM ViT-B and (optionally) the published cardiac M&Ms V1 release bundle:

```bash
python scripts/download_weights.py --download-medsam --download-cardiac-v1
```

For prostate V1/V2 (`prostate.v2.BIDMC`, etc.), restore authorized checkpoints from your local archive or `SharathSachin29/prostate-mri`'s `CHECKPOINT_MANIFEST.md` into `PROSTATE_CHECKPOINTS_DIR`:

```
weights/prostate/
  box_locator_BIDMC.pth
  prostate_BIDMC/
    adapter_best.pth
```

Verify every file's byte size and SHA-256 hash:

```bash
python scripts/verify_checkpoints.py
```

## 4. Launch the Backend

**Ubuntu / WSL2:**
```bash
bash scripts/start_backend.sh
```

**Windows (launches via Ubuntu WSL2):**
Double-click `scripts\Start-SAFE-MedSAM.cmd` or run:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1
```

- API base URL: `http://127.0.0.1:8000`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON schema: `http://127.0.0.1:8000/openapi.json`

## 5. Run Smoke Test

```bash
python scripts/smoke_test.py --base-url http://127.0.0.1:8000
```
