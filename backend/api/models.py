"""Model registry, organs metadata, and lifecycle unload endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query, Request

from backend.schemas.requests import UnloadModelsRequest

router = APIRouter(prefix="/api", tags=["Models"])


@router.get("/organs")
def list_organs(request: Request) -> dict:
    s = request.app.state.settings
    return {
        "organs": [
            {
                "id": "cardiac",
                "display_name": "Cardiac MRI (M&Ms)",
                "anatomical_structures": ["LV", "MYO", "RV"],
                "default_model_id": s.default_cardiac_model_id,
                "supported_ndim": [3, 4],
                "supported_modes": ["M5_TTA", "M1", "locator"],
                "default_mode": "M5_TTA",
                "selection_required_note": "User must explicitly select cardiac MRI. Uploaded NIfTI files are not auto-classified.",
            },
            {
                "id": "prostate",
                "display_name": "Prostate MRI (T2w Multi-Site)",
                "anatomical_structures": ["whole_gland"],
                "default_model_id": s.default_prostate_model_id,
                "supported_ndim": [3],
                "supported_modes": ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"],
                "default_mode": "B8",
                "selection_required_note": "User must explicitly select prostate MRI. Uploaded NIfTI files are not auto-classified.",
            },
        ]
    }


@router.get("/models")
def list_models(request: Request, organ: Optional[str] = Query(None, description="Optional filter: cardiac or prostate")) -> dict:
    registry = request.app.state.registry
    manager = request.app.state.model_manager
    models = registry.list_models(organ=organ)
    for m in models:
        raw_entry = registry.get_model(m["model_id"], organ=m["organ"])
        m["checkpoints_available"] = all(registry.checkpoint_availability(raw_entry).values())
    return {
        "schema_version": registry.schema_version,
        "defaults": registry.defaults,
        "active_organ": manager.status()["active_organ"],
        "active_model_id": manager.status()["active_model_id"],
        "count": len(models),
        "models": models,
    }


@router.post("/models/unload")
async def unload_models(request: Request, body: UnloadModelsRequest | None = None) -> dict:
    state = request.app.state
    unload_foundation = bool(body.unload_foundation) if body else False
    async with state.inference_lock.acquire():
        result = state.model_manager.unload_all(unload_foundation=unload_foundation)
    return {"status": "unloaded", **result}
