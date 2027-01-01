"""System, GPU telemetry, and inference queue monitoring endpoints."""

from __future__ import annotations

import platform
import torch
from fastapi import APIRouter, Request

from backend.core.gpu_manager import get_vram_stats

router = APIRouter(prefix="/api/system", tags=["System"])


@router.get("")
def system_info(request: Request) -> dict:
    state = request.app.state
    return {
        "service": "SAFE-MedSAM",
        "version": state.settings.app_version,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": state.foundation.device,
        "queue": state.inference_lock.status(),
        "models": state.model_manager.status(),
        "sessions": state.session_manager.counts(),
    }


@router.get("/gpu")
def gpu_status(request: Request) -> dict:
    state = request.app.state
    return {
        "vram": get_vram_stats(state.foundation.device),
        "foundation_loaded": state.foundation.is_loaded,
        "active_organ": state.model_manager.status()["active_organ"],
        "active_model_id": state.model_manager.status()["active_model_id"],
        "queue": state.inference_lock.status(),
    }
