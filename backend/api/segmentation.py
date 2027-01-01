"""Unified localization, segmentation, and test-time adaptation endpoints."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Dict

import numpy as np
from fastapi import APIRouter, Request

from backend.core.exceptions import ValidationError
from backend.core.gpu_manager import get_vram_stats
from backend.engines.cardiac.postprocessing import pack_cardiac_slice_to_native_nifti
from backend.engines.prostate.postprocessing import pack_prostate_slice_to_native_nifti
from backend.schemas.requests import AdaptRequest, LocalizeRequest, SegmentRequest
from backend.schemas.responses import LocalizeResponse, SegmentResponse
from backend.utils.visualization import (
    CARDIAC_COLORS_RGBA,
    PROSTATE_COLORS_RGBA,
    bytes_to_b64,
    render_overlay_png_bytes,
)

router = APIRouter(prefix="/api", tags=["Inference"])


def _resolve_mode_for_request(req: SegmentRequest) -> str | None:
    if req.mode is not None:
        return req.mode
    if req.organ == "cardiac" and req.enable_tta is not None:
        return "M5_TTA" if req.enable_tta else "M1"
    return None


@router.post("/localize", response_model=LocalizeResponse)
async def localize(request: Request, body: LocalizeRequest) -> LocalizeResponse:
    state = request.app.state
    entry, _mode, structs = state.registry.validate_request(
        organ=body.organ,
        model_id=body.model_id,
        mode=None,
        structures=body.structures,
        structure=body.structure,
    )
    if body.organ == "cardiac" and body.localization_mode != "L0":
        raise ValidationError(
            f"localization_mode='{body.localization_mode}' is prostate-only and cannot be used with cardiac MRI.",
            code="unsupported_localization_mode",
        )
    img_rec = state.session_manager.get_image(body.image_id)
    img_path = Path(img_rec["file_path"])

    def _run():
        sw = state.model_manager.ensure_active(body.organ, entry)
        if body.organ == "cardiac":
            res = state.model_manager.cardiac_engine.localize(
                img_path,
                entry=entry,
                slice_index=body.slice_index,
                frame_index=body.frame_index,
                structures=structs,
            )
        else:
            res = state.model_manager.prostate_engine.localize(
                img_path,
                entry=entry,
                slice_index=body.slice_index,
                frame_index=body.frame_index,
                localization_mode=body.localization_mode,
            )
        return sw, res

    async with state.inference_lock.acquire():
        loop = asyncio.get_running_loop()
        sw, res = await loop.run_in_executor(None, _run)

    return LocalizeResponse(
        request_id=request.state.request_id,
        organ=body.organ,
        model_id=entry["model_id"],
        image_id=body.image_id,
        slice_index=res["slice_index"],
        frame_index=res["frame_index"],
        image_hw=res["image_hw"],
        boxes_xyxy=res["boxes_xyxy"],
        locator_confidences=res["locator_confidences"],
        detected_structures=res["detected_structures"],
        missing_structures=res["missing_structures"],
        latency_ms=res["latency_ms"],
        model_switched=bool(sw["switched"]),
        localization_mode=body.localization_mode if body.organ == "prostate" else "L0",
        vram=get_vram_stats(state.foundation.device),
        warnings=res["warnings"],
    )


async def _run_segmentation(request: Request, body: SegmentRequest, *, force_adapt: bool = False) -> SegmentResponse:
    state = request.app.state
    requested_mode = _resolve_mode_for_request(body)
    if force_adapt and body.organ == "cardiac" and requested_mode in ("M1", "locator"):
        raise ValidationError(
            f"Mode '{requested_mode}' disables adaptation and cannot be used with /api/adapt.",
            code="adaptation_required",
        )
    if force_adapt and body.organ == "prostate" and requested_mode in ("B0", "B1"):
        raise ValidationError(
            f"Mode '{requested_mode}' disables adaptation and cannot be used with /api/adapt.",
            code="adaptation_required",
        )
    if force_adapt and requested_mode is None:
        requested_mode = "M5_TTA" if body.organ == "cardiac" else "B8"

    entry, mode, structs = state.registry.validate_request(
        organ=body.organ,
        model_id=body.model_id,
        mode=requested_mode,
        structures=body.structures,
        structure=body.structure,
    )
    if body.organ == "cardiac" and body.localization_mode != "L0":
        raise ValidationError(
            f"localization_mode='{body.localization_mode}' is prostate-only and cannot be used with cardiac MRI.",
            code="unsupported_localization_mode",
        )
    img_rec = state.session_manager.get_image(body.image_id)
    img_path = Path(img_rec["file_path"])
    result_id = uuid.uuid4().hex[:16]
    t_req = time.perf_counter()

    def _run():
        sw = state.model_manager.ensure_active(body.organ, entry)
        if body.organ == "cardiac":
            res = state.model_manager.cardiac_engine.segment(
                img_path,
                entry=entry,
                mode=mode,
                slice_index=body.slice_index,
                frame_index=body.frame_index,
                structures=structs,
                manual_box_xyxy=body.manual_box_xyxy,
                seed=body.seed,
            )
            ctx = res["context"]
            # Save binary mask array & native NIfTI export
            mask_path = state.settings.results_dir / f"{result_id}_mask.npy"
            np.save(mask_path, res["masks_final"])
            nifti_path = state.settings.results_dir / f"{result_id}_native.nii.gz"
            pack_cardiac_slice_to_native_nifti(res["masks_final"], ctx, nifti_path)

            # Render final + baseline overlays
            label_masks_final = {cid: res["masks_final"][cid - 1] for cid in (1, 2, 3)}
            label_masks_base = {cid: res["masks_base"][cid - 1] for cid in (1, 2, 3)}
            boxes_list = [res["boxes_xyxy"].get(s) for s in structs]
            final_png = render_overlay_png_bytes(ctx.slice_hw, label_masks_final, CARDIAC_COLORS_RGBA, boxes_list)
            base_png = render_overlay_png_bytes(ctx.slice_hw, label_masks_base, CARDIAC_COLORS_RGBA, boxes_list)
            overlay_path = state.settings.results_dir / f"{result_id}_overlay.png"
            overlay_path.write_bytes(final_png)
            overlays_b64 = (
                {"final": bytes_to_b64(final_png), "baseline": bytes_to_b64(base_png)} if body.include_overlays else {}
            )
            hw = [int(ctx.slice_hw.shape[0]), int(ctx.slice_hw.shape[1])]
            frame_used = ctx.frame_used
            slice_used = ctx.slice_index_used
            orig_shape = list(ctx.orig_shape)
            orig_axcodes = list(ctx.orig_axcodes)
            zooms_mm = [round(float(z), 4) for z in ctx.orig_zooms]
        else:
            res = state.model_manager.prostate_engine.segment(
                img_path,
                entry=entry,
                mode=mode,
                slice_index=body.slice_index,
                frame_index=body.frame_index,
                manual_box_xyxy=body.manual_box_xyxy,
                seed=body.seed,
                localization_mode=body.localization_mode,
            )
            ctx = res["context"]
            mask_path = state.settings.results_dir / f"{result_id}_mask.npy"
            np.save(mask_path, res["mask_final"])
            nifti_path = state.settings.results_dir / f"{result_id}_native.nii.gz"
            pack_prostate_slice_to_native_nifti(res["mask_final"], ctx, nifti_path)

            box_list = [res["boxes_xyxy"].get("whole_gland")]
            final_png = render_overlay_png_bytes(ctx.slice_hw, {1: res["mask_final"]}, PROSTATE_COLORS_RGBA, box_list)
            base_png = render_overlay_png_bytes(ctx.slice_hw, {1: res["mask_base"]}, PROSTATE_COLORS_RGBA, box_list)
            adapt_png = render_overlay_png_bytes(ctx.slice_hw, {1: res["mask_adapted"]}, PROSTATE_COLORS_RGBA, box_list)
            overlay_path = state.settings.results_dir / f"{result_id}_overlay.png"
            overlay_path.write_bytes(final_png)
            overlays_b64 = (
                {
                    "final": bytes_to_b64(final_png),
                    "baseline": bytes_to_b64(base_png),
                    "adapted": bytes_to_b64(adapt_png),
                }
                if body.include_overlays
                else {}
            )
            hw = [int(ctx.slice_hw.shape[0]), int(ctx.slice_hw.shape[1])]
            frame_used = 0
            slice_used = ctx.slice_index_used
            orig_shape = list(ctx.orig_shape)
            orig_axcodes = list(ctx.orig_axcodes)
            zooms_mm = [round(float(z), 4) for z in ctx.orig_zooms]

        return sw, res, mask_path, overlay_path, nifti_path, overlays_b64, hw, frame_used, slice_used, orig_shape, orig_axcodes, zooms_mm

    async with state.inference_lock.acquire() as queue_wait_ms:
        loop = asyncio.get_running_loop()
        (
            sw,
            res,
            mask_path,
            overlay_path,
            nifti_path,
            overlays_b64,
            hw,
            frame_used,
            slice_used,
            orig_shape,
            orig_axcodes,
            zooms_mm,
        ) = await loop.run_in_executor(None, _run)

    total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
    response_obj = SegmentResponse(
        request_id=request.state.request_id,
        result_id=result_id,
        image_id=body.image_id,
        session_id=img_rec["session_id"],
        organ=body.organ,
        model_id=entry["model_id"],
        checkpoint_identifiers=res["checkpoint_identifiers"],
        inference_mode=mode,
        slice_index=slice_used,
        frame_index=frame_used,
        image_hw=hw,
        orig_shape=orig_shape,
        orig_axcodes=orig_axcodes,
        zooms_mm=zooms_mm,
        structures_requested=structs,
        label_map=res["label_map"],
        prompt_source=res["prompt_source"],
        localization_mode=body.localization_mode if body.organ == "prostate" else "L0",
        bounding_boxes_xyxy=res["boxes_xyxy"],
        foreground_pixels_baseline=res["fg_base"],
        foreground_pixels_final=res["fg_final"],
        adaptation_performed=bool(res["adaptation_performed"]),
        safety_decision=res["safety_decision"],
        safety_reasons=res["safety_reasons"],
        rollback_verified=bool(res["rollback_verified"]),
        per_structure_diagnostics=res["per_structure_diagnostics"],
        overlays_png_base64=overlays_b64,
        artifact_urls={
            "result": f"/api/results/{result_id}",
            "mask": f"/api/results/{result_id}/mask",
            "overlay": f"/api/results/{result_id}/overlay",
            "export_nifti": f"/api/results/{result_id}/export",
        },
        latency_ms=total_ms,
        queue_wait_ms=round(queue_wait_ms, 2),
        model_switched=bool(sw["switched"]),
        switch_ms=float(sw["switch_ms"]),
        vram=get_vram_stats(state.foundation.device),
        warnings=res["warnings"],
    )

    state.session_manager.save_result(
        result_id=result_id,
        image_id=body.image_id,
        payload=response_obj.model_dump(exclude={"overlays_png_base64"}),
        mask_path=mask_path,
        overlay_path=overlay_path,
        nifti_export_path=nifti_path,
    )
    return response_obj


@router.post("/segment", response_model=SegmentResponse)
async def segment(request: Request, body: SegmentRequest) -> SegmentResponse:
    return await _run_segmentation(request, body, force_adapt=False)


@router.post("/adapt", response_model=SegmentResponse)
async def adapt(request: Request, body: AdaptRequest) -> SegmentResponse:
    return await _run_segmentation(request, body, force_adapt=True)
