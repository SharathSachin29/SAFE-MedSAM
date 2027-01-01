"""Standardized REST API response schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error: str
    code: str
    request_id: str
    detail: Dict[str, Any] = Field(default_factory=dict)


class ImageUploadResponse(BaseModel):
    request_id: str
    image_id: str
    session_id: str
    shape: List[int]
    ndim: int
    zooms_mm: List[float]
    orig_axcodes: List[str]
    dtype: str
    num_slices: int
    num_frames: int
    suggested_mid_slice: int
    file_size_bytes: int
    disclaimer: str = "Academic research prototype only — not for clinical use. User must explicitly select cardiac or prostate MRI."


class LocalizeResponse(BaseModel):
    request_id: str
    organ: str
    model_id: str
    image_id: str
    slice_index: int
    frame_index: int
    image_hw: List[int]
    boxes_xyxy: Dict[str, Optional[List[int]]]
    locator_confidences: Dict[str, float]
    detected_structures: List[str]
    missing_structures: List[str]
    latency_ms: float
    model_switched: bool
    localization_mode: str = "L0"
    vram: Dict[str, Any]
    warnings: List[str] = Field(default_factory=list)


class SegmentResponse(BaseModel):
    request_id: str
    result_id: str
    image_id: str
    session_id: str
    organ: str
    model_id: str
    checkpoint_identifiers: Dict[str, str]
    inference_mode: str
    slice_index: int
    frame_index: int
    image_hw: List[int]
    orig_shape: List[int]
    orig_axcodes: List[str]
    zooms_mm: List[float]
    structures_requested: List[str]
    label_map: Dict[str, str]
    prompt_source: str
    localization_mode: str = "L0"
    bounding_boxes_xyxy: Dict[str, Optional[List[int]]]
    foreground_pixels_baseline: Dict[str, int]
    foreground_pixels_final: Dict[str, int]
    adaptation_performed: bool
    safety_decision: str
    safety_reasons: List[str]
    rollback_verified: bool
    per_structure_diagnostics: Dict[str, Any]
    overlays_png_base64: Dict[str, str] = Field(default_factory=dict)
    artifact_urls: Dict[str, str]
    latency_ms: float
    queue_wait_ms: float
    model_switched: bool
    switch_ms: float
    vram: Dict[str, Any]
    warnings: List[str] = Field(default_factory=list)
    disclaimer: str = "Research prototype only — not for clinical use. No Dice/HD95 is computed without independent ground truth."
