# Frontend Integration Guide (`v1.0.0-backend`, React / Next.js)

This repository is frozen as an **API-only research backend**. Connect your React, Next.js, or Vite frontend directly to `http://127.0.0.1:8000` using [`FINAL_API_CONTRACT.md`](FINAL_API_CONTRACT.md) and [`openapi.json`](openapi.json).

---

## 1. CORS & Local Connection
- Default allowed origins (`SAFE_MEDSAM_CORS_ORIGINS`): `http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, `http://127.0.0.1:5173`.
- No credentials/cookies required (`allow_credentials=False`).
- Every response includes `X-Request-ID` for correlating UI error toasts with backend logs.

## 2. Workstation Flow → Endpoint Mapping

| UI Feature | Endpoint | Key Field(s) |
|---|---|---|
| Backend readiness badge | `GET /api/health` | `status`, `active_organ`, `active_model_id`, `device` |
| GPU VRAM monitor (poll 2–5 s) | `GET /api/system/gpu` | `allocated_mib`, `peak_allocated_mib`, `free_mib` |
| Organ / model selectors | `GET /api/organs`, `GET /api/models?organ=...` | `defaults`, `supported_modes`, `known_limitations` |
| Drag-and-drop NIfTI upload | `POST /api/images/upload` | `image_id`, `session_id`, `num_slices`, `num_frames`, `suggested_mid_slice` |
| Slice / temporal frame viewer | `GET /api/images/{id}/slice?slice_index=Z&frame_index=T` | PNG bytes + `X-SAFE-MedSAM-Slice-Index` |
| Auto-box preview | `POST /api/localize` | `boxes_xyxy`, `missing_structures`, `localization_mode` |
| Run segmentation + TTA | `POST /api/segment` (or `POST /api/adapt`) | `bounding_boxes_xyxy`, `foreground_pixels_final`, `safety_decision`, `rollback_verified` |
| Side-by-side overlays | Response `overlays_png_base64` | `.baseline`, `.adapted` (prostate), `.final` |
| Export mask (`.npy` / `.nii.gz`) | `artifact_urls.mask` / `artifact_urls.export_nifti` | Preserves native affine & spacing |
| Free VRAM button | `POST /api/models/unload` | `{"unload_foundation": true}` |
| Reset / close workspace | `DELETE /api/sessions/{session_id}` | Removes temporary uploaded/output files |

## 3. Recommended UI Defaults
- **Cardiac MRI:** `model_id` = `cardiac.mnms.v1.fold_D.seed42`, `mode` = `M5_TTA`, `structures` = `["LV", "MYO", "RV"]`, hide/disable `localization_mode` selector (`L0` only).
- **Prostate MRI:** `model_id` = `prostate.v2.BIDMC`, `mode` = `B8`, `structure` = `"whole_gland"`, offer `localization_mode` selector (`L5` labeled *"Recommended for 3D volumes"*, `L3` *"Single-slice largest CC"*, `L0` *"Backward-compatible default"*). Note: `L5` takes slightly longer on first call for a volume because it scans all slices of that single patient volume.

## 4. Mandatory Safety & UX Disclaimers
1. **Explicit organ selection:** Never auto-guess cardiac vs prostate from a NIfTI file.
2. **Research-only banner:** Clearly display *"Academic research prototype only — not for clinical use."*
3. **Missing structure honesty:** If `missing_structures` contains `"LV"` (or `"MYO"`, `"RV"`, `"whole_gland"`), display an explicit *"Not detected on this slice"* badge — never show empty masks as success.
4. **Prostate `B8` score caveat:** Display `b8_risk_score` as an **uncalibrated linear z-score** (outer-site AUROC `0.5153`), **never** as a clinical probability of harm. Use `b8_risk_display_sigmoid` only as an uncalibrated visual indicator if desired.
5. **Cardiac `M8` omission note:** Show `M8` is disabled online and render raw zero-parameter signals (`prompt_stability`, `area_change`, `mask_disagreement`, `post_entropy`, `param_drift`).
6. **Single-slice scope:** Label outputs as **single-slice** predictions (never full-volume 3D segmentation).
7. **No fabricated accuracy:** Never render Dice or HD95 for live uploaded scans unless ground truth is separately supplied.
8. **Resilient error states:** Show retry UI for `503 queue_full`, `500 gpu_oom`, and actionable guidance for `503 checkpoint_missing` / `400 cross_organ_mismatch`.
