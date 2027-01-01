# SAFE-MedSAM Final API Contract (`v1.0.0-backend`)

**Base URL:** `http://127.0.0.1:8000` (configurable via `SAFE_MEDSAM_HOST` / `SAFE_MEDSAM_PORT`)  
**Interactive Docs:** `GET /docs` (Swagger UI) · **Machine Schema:** [`docs/openapi.json`](openapi.json) (`GET /openapi.json`)  
**Protocol Guarantees:** Explicit `organ` selection required · No weight merging · Single-flight GPU lock (`6 GB` VRAM safe) · Strict SHA-256 verification · Zero Dice/HD95 fabricated on live uploads.

---

## 1. Endpoints Overview (17 Routes)

| Method | Path | Category | Summary |
|---|---|---|---|
| `GET` | `/api/health` | Health | Readiness, device, checkpoint presence, active organ/model |
| `GET` | `/api/system` | System | Runtime versions, queue state, switch history, session count |
| `GET` | `/api/system/gpu` | System | Real-time CUDA VRAM (`allocated_mib`, `reserved_mib`, `peak_allocated_mib`, `free_mib`) |
| `GET` | `/api/organs` | Registry | Supported organs (`cardiac`, `prostate`), structures, defaults, modes |
| `GET` | `/api/models` | Registry | Sanitized model registry (`18` entries; filter `?organ=cardiac\|prostate`) |
| `POST` | `/api/models/unload` | System | Release adapters (`{"unload_foundation": true}` also unloads MedSAM ViT-B) |
| `POST` | `/api/images/upload` | Images | Multipart NIfTI upload (`.nii` / `.nii.gz`, 3D or 4D); returns `image_id`, `session_id`, geometry |
| `GET` | `/api/images/{image_id}/metadata` | Images | Volume shape, voxel zooms (mm), orientation `axcodes`, slice/frame bounds |
| `GET` | `/api/images/{image_id}/slice` | Images | Normalized PNG preview (`?slice_index=Z&frame_index=T`) |
| `POST` | `/api/localize` | Inference | Automatic bounding-box localization only (`localization_mode` for prostate) |
| `POST` | `/api/segment` | Inference | Baseline or adapted segmentation + safety diagnostics + overlays + export URLs |
| `POST` | `/api/adapt` | Inference | Alias of `/api/segment` enforcing adaptation-enabled mode |
| `GET` | `/api/results/{result_id}` | Results | Retrieve saved inference metadata JSON |
| `GET` | `/api/results/{result_id}/mask` | Results | Download segmentation label array (`.npy`) |
| `GET` | `/api/results/{result_id}/overlay` | Results | Download final overlay PNG (`image/png`) |
| `GET` | `/api/results/{result_id}/export` | Results | Download native-space NIfTI mask (`.nii.gz`) with original affine & spacing |
| `DELETE` | `/api/sessions/{session_id}` | Sessions | Delete session uploads, results, and temporary files |

---

## 2. Supported MRI Formats & Geometry
- **Extensions:** `.nii`, `.nii.gz` (validated; DICOM rejected cleanly with `400 unsupported_file_format`).
- **Limits (configurable via `.env`):** `SAFE_MEDSAM_MAX_UPLOAD_MB=256`, `SAFE_MEDSAM_MAX_DECOMPRESSED_MB=512`.
- **Cardiac MRI:** 3D or 4D short-axis cine NIfTI; canonical RAS short-axis extraction; structures `["LV", "MYO", "RV"]` (`0=BG, 1=LV, 2=MYO, 3=RV`); single slice per request (`frame_index`, `slice_index`).
- **Prostate MRI:** 3D T2w axial NIfTI (`frame_index=0` only); canonical RAS+; structure `"whole_gland"` (`0=BG, 1=whole_gland`); single slice per request (`slice_index`).

---

## 3. Modes & Defaults

| Organ | Default Model ID | Allowed Inference Modes | Default Mode | Localization Modes |
|---|---|---|---|---|
| **`cardiac`** | `cardiac.mnms.v1.fold_D.seed42` | `M5_TTA`, `M1`, `locator` | `M5_TTA` | `L0` only (`L3`/`L5` return HTTP `400`) |
| **`prostate`** | `prostate.v2.BIDMC` | `B0`, `B1`, `B2`, `B3`, `B4`, `B5`, `B6`, `B7`, `B8` | `B8` | `L0` (default), `L3`, **`L5` (recommended for 3D volumes)** |

### Prostate Localization Modes
- **`L0` *(backward-compatible default)*:** Single-slice union bounding box (`prob > 0.35`, `min_area=20`, `pad=12`).
- **`L3` *(opt-in)*:** Single-slice largest connected component (`largest_cc=True`). Removes disconnected false-positive blobs (verified on `BIDMC_Case04 z=44`: `15,388 → 1,906` px, `-87.6%`).
- **`L5` *(recommended for compatible 3D prostate volumes)*:** Volume-context longest contiguous z-run (`max_gap=2`) with linear gap interpolation on top of `L3`, operating strictly on the **single uploaded volume** with zero cross-patient state. Recovers missed internal slices and suppresses isolated outliers.

---

## 4. Request Schemas (`extra="forbid"`)

### `POST /api/localize` (`LocalizeRequest`)
```json
{
  "organ": "prostate",
  "image_id": "<16-hex-id>",
  "model_id": null,
  "slice_index": 21,
  "frame_index": 0,
  "structures": null,
  "structure": "whole_gland",
  "localization_mode": "L5"
}
```

### `POST /api/segment` & `POST /api/adapt` (`SegmentRequest` / `AdaptRequest`)
```json
{
  "organ": "cardiac",
  "image_id": "<16-hex-id>",
  "model_id": null,
  "slice_index": 6,
  "frame_index": 0,
  "structures": ["LV", "MYO", "RV"],
  "structure": null,
  "mode": "M5_TTA",
  "localization_mode": "L0",
  "enable_tta": true,
  "manual_box_xyxy": null,
  "seed": 42,
  "include_overlays": true
}
```
- `/api/adapt` rejects non-adaptive modes (`M1`, `locator`, `B0`, `B1`) with HTTP `400 adaptation_required`.

---

## 5. Key Response Schemas

### `LocalizeResponse`
`request_id`, `organ`, `model_id`, `image_id`, `slice_index`, `frame_index`, `image_hw`, `boxes_xyxy` (`Dict[str, [x1,y1,x2,y2] | null]`), `locator_confidences`, `detected_structures`, `missing_structures`, `latency_ms`, `model_switched`, `localization_mode`, `vram`, `warnings`.

### `SegmentResponse`
`request_id`, `result_id`, `image_id`, `session_id`, `organ`, `model_id`, `checkpoint_identifiers` (SHA-256), `inference_mode`, `slice_index`, `frame_index`, `image_hw`, `orig_shape`, `orig_axcodes`, `zooms_mm`, `structures_requested`, `label_map`, `prompt_source`, `localization_mode`, `bounding_boxes_xyxy`, `foreground_pixels_baseline`, `foreground_pixels_final`, `adaptation_performed`, `safety_decision` (`accept`/`reject`/`skip`/`not_run`), `safety_reasons`, `rollback_verified`, `per_structure_diagnostics`, `overlays_png_base64` (`baseline`, `adapted` [prostate], `final`), `artifact_urls` (`result`, `mask`, `overlay`, `export_nifti`), `latency_ms`, `queue_wait_ms`, `model_switched`, `switch_ms`, `vram`, `warnings`, `disclaimer`.

---

## 6. Standardized Error Contract
Every error returns JSON plus response header `X-Request-ID`:
```json
{
  "error": "Human-readable description",
  "code": "cross_organ_mismatch",
  "request_id": "a1b2c3d4e5f60718",
  "detail": {}
}
```
Common status/code pairs:
- `400`: `unsupported_file_format`, `empty_upload`, `corrupt_nifti`, `unsupported_dimensions`, `invalid_slice_index`, `invalid_frame_index`, `invalid_box`, `cross_organ_mismatch`, `invalid_structure`, `unsupported_mode`, `unsupported_localization_mode`, `adaptation_required`.
- `404`: `not_found`, `artifact_missing`.
- `413`: `payload_too_large`.
- `422`: Pydantic schema validation error (e.g., unknown field or invalid `organ` literal).
- `503`: `medsam_repo_missing`, `checkpoint_missing`, `queue_full`.
- `500`: `checkpoint_hash_mismatch`, `checkpoint_incompatible`, `gpu_oom`, `rollback_failed`.
