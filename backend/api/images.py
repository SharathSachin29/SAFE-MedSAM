"""Image upload, metadata inspection, slice preview, and session cleanup endpoints."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import Response

from backend.core.exceptions import PayloadTooLargeError
from backend.schemas.responses import ImageUploadResponse
from backend.utils.nifti_io import (
    check_gzip_decompressed_size,
    extract_preview_slice,
    inspect_nifti_metadata,
    validate_nifti_filename,
)
from backend.utils.visualization import render_grayscale_png_bytes

router = APIRouter(prefix="/api", tags=["Images"])


@router.post("/images/upload", response_model=ImageUploadResponse)
async def upload_image(
    request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
) -> ImageUploadResponse:
    state = request.app.state
    settings = state.settings
    ext = validate_nifti_filename(file.filename or "")

    # Read with strict byte cap
    raw = await file.read(settings.max_upload_bytes + 1)
    if len(raw) == 0:
        from backend.core.exceptions import ValidationError
        raise ValidationError("Uploaded file is empty.", code="empty_upload")
    if len(raw) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            f"Upload exceeds maximum allowed size of {settings.max_upload_bytes // (1024**2)} MiB.",
        )

    if ext == ".nii.gz":
        check_gzip_decompressed_size(raw, settings.max_decompressed_bytes)

    image_id = uuid.uuid4().hex[:16]
    dest = settings.uploads_dir / f"{image_id}{ext}"
    dest.write_bytes(raw)

    try:
        meta = inspect_nifti_metadata(dest)
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    rec = state.session_manager.register_image(
        image_id=image_id,
        file_path=dest,
        metadata=meta,
        session_id=session_id,
    )
    return ImageUploadResponse(
        request_id=request.state.request_id,
        image_id=image_id,
        session_id=rec["session_id"],
        shape=meta["shape"],
        ndim=meta["ndim"],
        zooms_mm=meta["zooms_mm"],
        orig_axcodes=meta["orig_axcodes"],
        dtype=meta["dtype"],
        num_slices=meta["num_slices"],
        num_frames=meta["num_frames"],
        suggested_mid_slice=meta["suggested_mid_slice"],
        file_size_bytes=len(raw),
    )


@router.get("/images/{image_id}/metadata")
def get_image_metadata(request: Request, image_id: str) -> dict:
    rec = request.app.state.session_manager.get_image(image_id)
    return {
        "image_id": rec["image_id"],
        "session_id": rec["session_id"],
        **rec["metadata"],
    }


@router.get("/images/{image_id}/slice")
def get_image_slice_png(
    request: Request,
    image_id: str,
    slice_index: int = Query(0, ge=0),
    frame_index: int = Query(0, ge=0),
) -> Response:
    rec = request.app.state.session_manager.get_image(image_id)
    sl, zi, fi = extract_preview_slice(Path(rec["file_path"]), slice_index=slice_index, frame_index=frame_index)
    png = render_grayscale_png_bytes(sl)
    return Response(
        content=png,
        media_type="image/png",
        headers={
            "X-SAFE-MedSAM-Slice-Index": str(zi),
            "X-SAFE-MedSAM-Frame-Index": str(fi),
            "Cache-Control": "no-store",
        },
    )


@router.delete("/sessions/{session_id}")
def delete_session(request: Request, session_id: str) -> dict:
    return request.app.state.session_manager.delete_session(session_id)
