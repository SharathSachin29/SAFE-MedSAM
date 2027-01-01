# SAFE-MedSAM — REST API Documentation

Base URL (default): `http://127.0.0.1:8000`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`  
OpenAPI Schema: `http://127.0.0.1:8000/openapi.json`

> **Important:** The API never auto-classifies whether an uploaded NIfTI volume is cardiac or prostate MRI. Callers **must** explicitly specify `"organ": "cardiac"` or `"organ": "prostate"`. No Dice/HD95 metrics are ever fabricated for live uploads without independent ground truth.

---

## Endpoints Summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, device, checkpoint presence, active organ/model |
| `GET` | `/api/system` | Python/PyTorch/CUDA info, queue stats, model switch history, session counts |
| `GET` | `/api/system/gpu` | Real-time CUDA VRAM allocated/reserved/peak/free telemetry |
| `GET` | `/api/organs` | Supported organs (`cardiac`, `prostate`), structures, and modes |
| `GET` | `/api/models` | Full sanitized model registry (`?organ=cardiac\|prostate` filter) |
| `POST` | `/api/models/unload` | Release active organ adapters (and optionally frozen MedSAM ViT-B) |
| `POST` | `/api/images/upload` | Upload `.nii` or `.nii.gz` volume (3D or 4D); returns `image_id`, `session_id`, geometry |
| `GET` | `/api/images/{image_id}/metadata` | Inspect uploaded volume shape, spacing, orientation, slices, frames |
| `GET` | `/api/images/{image_id}/slice` | Render normalized grayscale PNG slice (`?slice_index=N&frame_index=T`) |
| `POST` | `/api/localize` | Run organ-specific automatic bounding-box localization only |
| `POST` | `/api/segment` | Run full segmentation (baseline or adapted + safety diagnostics) |
| `POST` | `/api/adapt` | Alias of `/api/segment` enforcing an adaptation-enabled mode |
| `GET` | `/api/results/{result_id}` | Retrieve saved result JSON metadata |
| `GET` | `/api/results/{result_id}/mask` | Download binary/label mask array (`.npy`) |
| `GET` | `/api/results/{result_id}/overlay` | Download final segmentation overlay PNG |
| `GET` | `/api/results/{result_id}/export` | Download mask packed into exact native NIfTI geometry (`.nii.gz`) |
| `DELETE` | `/api/sessions/{session_id}` | Delete session uploads, results, and temporary files |

---

## Example Workflows (`curl`)

### 1. Upload a NIfTI Volume
```bash
curl -s -X POST http://127.0.0.1:8000/api/images/upload \
  -F "file=@scan.nii.gz"
```

### 2. Cardiac MRI Segmentation (`LV`, `MYO`, `RV` with `M5_TTA`)
```bash
curl -s -X POST http://127.0.0.1:8000/api/segment \
  -H "Content-Type: application/json" \
  -d '{
    "organ": "cardiac",
    "image_id": "<IMAGE_ID>",
    "frame_index": 0,
    "slice_index": 5,
    "structures": ["LV", "MYO", "RV"],
    "enable_tta": true
  }'
```

### 3. Prostate MRI Segmentation (`whole_gland` with `B8`)
```bash
curl -s -X POST http://127.0.0.1:8000/api/segment \
  -H "Content-Type: application/json" \
  -d '{
    "organ": "prostate",
    "image_id": "<IMAGE_ID>",
    "slice_index": 12,
    "structure": "whole_gland",
    "mode": "B8"
  }'
```

### 4. Export Native-Space NIfTI Mask
```bash
curl -OJ http://127.0.0.1:8000/api/results/<RESULT_ID>/export
```

### 5. Standardized Error Format
All errors return JSON with `X-Request-ID`:
```json
{
  "error": "Model 'prostate.v2.BIDMC' belongs to organ 'prostate', not 'cardiac'. Cross-organ model selection is strictly forbidden.",
  "code": "cross_organ_mismatch",
  "request_id": "a1b2c3d4e5f60718",
  "detail": {
    "model_id": "prostate.v2.BIDMC",
    "model_organ": "prostate",
    "requested_organ": "cardiac"
  }
}
```
