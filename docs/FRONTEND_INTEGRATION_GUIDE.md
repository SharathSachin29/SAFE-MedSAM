# Frontend Integration Guide (React / Next.js)

This backend is intentionally **API-only** (no custom frontend included yet) and is designed to connect directly to a dedicated React or Next.js workstation.

## 1. CORS & Base URL
Configure allowed frontend origins via `SAFE_MEDSAM_CORS_ORIGINS` in `.env` (default allows `http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, `http://127.0.0.1:5173`).

## 2. Recommended Workstation Flows

| UI Feature | Backend Endpoint(s) |
|---|---|
| Dashboard health / readiness badge | `GET /api/health` |
| GPU VRAM monitor & active organ badge | `GET /api/system/gpu` (poll every 2–5 s) |
| Organ & model dropdown | `GET /api/organs`, `GET /api/models?organ=...` |
| Drag-and-drop NIfTI upload | `POST /api/images/upload` |
| Slice / cardiac temporal frame slider | `GET /api/images/{image_id}/slice?slice_index=Z&frame_index=T` |
| Auto-box preview | `POST /api/localize` |
| Run segmentation & safety diagnostics | `POST /api/segment` (or `POST /api/adapt`) |
| Baseline vs adapted comparison | Use `overlays_png_base64.baseline`, `.adapted` (prostate), `.final` |
| Export native-space `.nii.gz` mask | `GET /api/results/{result_id}/export` |
| Free GPU VRAM button | `POST /api/models/unload` (`{"unload_foundation": true}`) |
| Cleanup on workspace close | `DELETE /api/sessions/{session_id}` |

## 3. Critical UI Safety Rules
1. Require **explicit organ selection** (`Cardiac MRI` vs `Prostate MRI`) before enabling inference.
2. Always display a **research-only disclaimer** — not for clinical use.
3. For cardiac MRI, show `M8` omission note and display raw zero-parameter signals (`prompt_stability`, `area_change`, `mask_disagreement`, `post_entropy`, `param_drift`).
4. For prostate MRI, do **not** present `b8_risk_score` as a calibrated clinical probability (mean outer-site AUROC `0.5153`).
5. Handle `503 queue_full` / `gpu_oom` gracefully with a retry banner — backend runs single-flight GPU inference for 6 GB VRAM safety.
6. Never display Dice or HD95 for live uploaded scans unless ground truth is separately supplied.
