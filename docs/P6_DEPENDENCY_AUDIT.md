# P6 — Dependency Audit

## Verified Working Environment (`medsam_env`, Read-Only)
- **OS:** Ubuntu WSL2 on Windows 11
- **Python:** `3.11.18`
- **PyTorch:** `2.15.0+cu132` (CUDA `13.2`, RTX 3050 6 GB Laptop GPU)
- **Scientific / Imaging:** `numpy`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `pandas 3.1.2`, `nibabel`, `skimage`, `cv2`, `PIL`
- **API:** `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `httpx`

## Audit Notes
1. **`pytest` absent in existing `medsam_env`:** Listed as a dependency in `requirements.txt` for fresh virtual environments; we did **not** install or modify anything in `medsam_env` to preserve research reproducibility. All `19/19` unit/regression tests run cleanly via a stdlib shim.
2. **Zero cloud/external inference SDKs:** No OpenAI, Anthropic, AWS, GCP, Azure, WandB, telemetry, or external MRI API packages are imported anywhere in `backend/`.
3. **Starlette deprecation warning:** `httpx` with `starlette.testclient` emits a harmless deprecation notice (`httpx2` suggested); no runtime impact on `uvicorn` or API responses.
4. **Unsupported environments:** Native Windows CUDA without WSL2 is untested; macOS MPS is untested; multi-worker (`--workers > 1`) mode is intentionally unsupported on 6 GB VRAM.
