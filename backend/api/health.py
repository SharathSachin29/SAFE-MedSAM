"""Health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health")
def health(request: Request) -> dict:
    state = request.app.state
    registry = state.registry
    manager = state.model_manager
    settings = state.settings

    cardiac_entry = registry.get_model(settings.default_cardiac_model_id, organ="cardiac")
    prostate_entry = registry.get_model(settings.default_prostate_model_id, organ="prostate")
    cardiac_avail = registry.checkpoint_availability(cardiac_entry)
    prostate_avail = registry.checkpoint_availability(prostate_entry)
    foundation_exists = settings.medsam_ckpt_path.is_file()

    return {
        "status": "ok",
        "service": "SAFE-MedSAM",
        "version": settings.app_version,
        "device": state.foundation.device,
        "foundation_checkpoint_available": foundation_exists,
        "foundation_loaded": state.foundation.is_loaded,
        "default_cardiac_model": settings.default_cardiac_model_id,
        "cardiac_checkpoints_available": all(cardiac_avail.values()),
        "default_prostate_model": settings.default_prostate_model_id,
        "prostate_checkpoints_available": all(prostate_avail.values()),
        "active_organ": manager.status()["active_organ"],
        "active_model_id": manager.status()["active_model_id"],
        "disclaimer": "Academic research prototype only — not cleared for clinical use.",
    }
