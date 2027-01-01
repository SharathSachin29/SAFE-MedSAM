"""Result retrieval, binary mask download, overlay PNG, and native NIfTI export endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response

from backend.core.exceptions import NotFoundError

router = APIRouter(prefix="/api/results", tags=["Results"])


@router.get("/{result_id}")
def get_result(request: Request, result_id: str) -> dict:
    rec = request.app.state.session_manager.get_result(result_id)
    return rec["payload"]


@router.get("/{result_id}/mask")
def get_result_mask(request: Request, result_id: str) -> Response:
    rec = request.app.state.session_manager.get_result(result_id)
    mask_p = Path(rec["mask_path"])
    if not mask_p.is_file():
        raise NotFoundError("Saved mask array is missing.", code="artifact_missing")
    return FileResponse(
        path=str(mask_p),
        media_type="application/octet-stream",
        filename=f"{result_id}_mask.npy",
    )


@router.get("/{result_id}/overlay")
def get_result_overlay(request: Request, result_id: str) -> Response:
    rec = request.app.state.session_manager.get_result(result_id)
    ov_p = Path(rec["overlay_path"]) if rec.get("overlay_path") else None
    if ov_p is None or not ov_p.is_file():
        raise NotFoundError("Saved overlay PNG is missing.", code="artifact_missing")
    return FileResponse(path=str(ov_p), media_type="image/png", filename=f"{result_id}_overlay.png")


@router.get("/{result_id}/export")
def export_result_nifti(request: Request, result_id: str) -> Response:
    rec = request.app.state.session_manager.get_result(result_id)
    nii_p = Path(rec["nifti_export_path"]) if rec.get("nifti_export_path") else None
    if nii_p is None or not nii_p.is_file():
        raise NotFoundError("Native NIfTI export is missing.", code="artifact_missing")
    payload = rec["payload"]
    return FileResponse(
        path=str(nii_p),
        media_type="application/gzip",
        filename=f"safe_medsam_{payload['organ']}_f{payload['frame_index']}_z{payload['slice_index']}.nii.gz",
        headers={
            "X-SAFE-MedSAM-Organ": payload["organ"],
            "X-SAFE-MedSAM-Model-Id": payload["model_id"],
            "X-SAFE-MedSAM-Rollback-Verified": str(payload["rollback_verified"]),
        },
    )
