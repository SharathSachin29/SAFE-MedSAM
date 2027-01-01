"""Validated REST API request schemas."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class LocalizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organ: Literal["cardiac", "prostate"] = Field(..., description="Explicit MRI organ selection (no auto-classification).")
    image_id: str = Field(..., description="Uploaded NIfTI image identifier from /api/images/upload.")
    model_id: Optional[str] = Field(None, description="Optional registry model ID; defaults to fixed validated model for the organ.")
    slice_index: Optional[int] = Field(None, ge=0, description="Zero-based slice index (default: mid-slice).")
    frame_index: int = Field(0, ge=0, description="Temporal frame index for 4D cardiac cine MRI (ignored for 3D).")
    structures: Optional[List[str]] = Field(None, description="Cardiac structures subset: LV, MYO, RV.")
    structure: Optional[str] = Field(None, description="Single structure: whole_gland for prostate.")
    localization_mode: Literal["L0", "L3", "L5"] = Field(
        "L0",
        description="Prostate-only localization mode. L0=backward-compatible default union box; L3=single-slice largest CC; L5=recommended mode for compatible 3D prostate volumes (volume-context longest-run + gap<=2 interpolation on the single uploaded volume only).",
    )


class SegmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organ: Literal["cardiac", "prostate"] = Field(..., description="Explicit MRI organ selection (no auto-classification).")
    image_id: str = Field(..., description="Uploaded NIfTI image identifier.")
    model_id: Optional[str] = Field(None, description="Optional registry model ID.")
    slice_index: Optional[int] = Field(None, ge=0, description="Zero-based slice index (default: mid-slice).")
    frame_index: int = Field(0, ge=0, description="Temporal frame index for 4D cardiac cine MRI.")
    structures: Optional[List[str]] = Field(None, description="Cardiac structures: ['LV', 'MYO', 'RV'].")
    structure: Optional[str] = Field(None, description="Prostate structure: 'whole_gland'.")
    mode: Optional[str] = Field(
        None,
        description="Organ-specific inference mode. Cardiac: M5_TTA, M1, locator. Prostate: B0..B8 (default B8).",
    )
    localization_mode: Literal["L0", "L3", "L5"] = Field(
        "L0",
        description="Prostate-only localization mode. L0=backward-compatible default union box; L3=single-slice largest CC; L5=recommended mode for compatible 3D prostate volumes (volume-context longest-run + gap<=2 interpolation on the single uploaded volume only).",
    )
    enable_tta: Optional[bool] = Field(
        None,
        description="Convenience flag for cardiac (true -> M5_TTA, false -> M1) when mode is omitted.",
    )
    manual_box_xyxy: Optional[List[float]] = Field(
        None,
        min_length=4,
        max_length=4,
        description="Optional manual box prompt [x1, y1, x2, y2] in canonical slice pixel coordinates.",
    )
    seed: int = Field(42, ge=0, le=2**31 - 1, description="Deterministic RNG seed for episodic TTA perturbations.")
    include_overlays: bool = Field(True, description="Include base64 PNG overlay(s) inline in the JSON response.")


class AdaptRequest(SegmentRequest):
    """Explicit alias enforcing test-time adaptation enabled on /api/adapt."""

    enable_tta: Optional[bool] = Field(True, description="Adaptation is enabled on /api/adapt.")


class UnloadModelsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unload_foundation: bool = Field(
        False,
        description="If true, also unloads the shared frozen MedSAM ViT-B backbone from GPU VRAM.",
    )
