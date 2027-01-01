"""SAFE-MedSAM Integrated FastAPI Backend Application Entrypoint."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api import export, health, images, models, segmentation, system
from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.config import Settings, load_settings
from backend.core.exceptions import SAFEMedSAMError
from backend.core.gpu_manager import GPUFoundationManager
from backend.core.inference_lock import BoundedInferenceLock
from backend.core.model_manager import ModelManager
from backend.core.model_registry import ModelRegistry
from backend.core.session_manager import SessionManager


def _configure_logging(settings: Settings) -> None:
    settings.ensure_runtime_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or load_settings()
    _configure_logging(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        # Clean shutdown: release GPU references safely
        try:
            app.state.model_manager.unload_all(unload_foundation=True)
        except Exception:
            pass

    app = FastAPI(
        title="SAFE-MedSAM Integrated Backend API",
        version=cfg.app_version,
        description=(
            "Unified research backend API serving two independently trained medical MRI segmentation engines:\n"
            "- **Cardiac MRI (`SAFE-MedSAM-MnMs` V1):** LV, MYO, RV (3D/4D short-axis cine NIfTI).\n"
            "- **Prostate MRI (`SAFE-MedSAM` V1/V2):** whole_gland (3D T2w NIfTI, B0–B8 modes).\n\n"
            "**Research Prototype Only:** Not cleared for clinical diagnosis or treatment. "
            "No neural network weights are merged. User must explicitly select the MRI organ."
        ),
        lifespan=lifespan,
    )

    # Wire shared services into app.state (single worker, lazy model loading)
    verifier = CheckpointVerifier(enabled=cfg.verify_checksums)
    registry = ModelRegistry(cfg)
    foundation = GPUFoundationManager(cfg, verifier)
    model_manager = ModelManager(cfg, registry, foundation, verifier)
    inference_lock = BoundedInferenceLock(max_queue_size=cfg.max_queue_size, timeout_sec=cfg.queue_timeout_sec)
    session_manager = SessionManager(cfg)

    app.state.settings = cfg
    app.state.verifier = verifier
    app.state.registry = registry
    app.state.foundation = foundation
    app.state.model_manager = model_manager
    app.state.inference_lock = inference_lock
    app.state.session_manager = session_manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = uuid.uuid4().hex[:16]
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(SAFEMedSAMError)
    async def handle_domain_error(request: Request, exc: SAFEMedSAMError):
        req_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.message,
                "code": exc.code,
                "request_id": req_id,
                "detail": exc.detail,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=422,
            content={
                "error": "Request schema validation failed.",
                "code": "schema_validation_error",
                "request_id": req_id,
                "detail": {"errors": exc.errors()},
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", "unknown")
        logging.getLogger("safe_medsam.api").exception("Unhandled error request_id=%s", req_id)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error during request processing.",
                "code": "internal_server_error",
                "request_id": req_id,
                "detail": {"type": type(exc).__name__},
            },
        )

    app.include_router(health.router)
    app.include_router(system.router)
    app.include_router(models.router)
    app.include_router(images.router)
    app.include_router(segmentation.router)
    app.include_router(export.router)

    @app.get("/", tags=["Root"])
    def root() -> dict:
        return {
            "service": "SAFE-MedSAM Integrated Backend",
            "version": cfg.app_version,
            "docs": "/docs",
            "openapi": "/openapi.json",
            "health": "/api/health",
            "disclaimer": "Academic research prototype only — not for clinical use.",
        }

    return app


app = create_app()
