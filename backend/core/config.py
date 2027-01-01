"""Portable environment-driven configuration for SAFE-MedSAM."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _parse_csv(value: str, default: List[str]) -> List[str]:
    if not value.strip():
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Central runtime configuration loaded from environment variables."""

    app_name: str = "SAFE-MedSAM Integrated Backend"
    app_version: str = "1.0.0"
    host: str = field(default_factory=lambda: os.environ.get("SAFE_MEDSAM_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("SAFE_MEDSAM_PORT", "8000")))
    device_preference: str = field(default_factory=lambda: os.environ.get("SAFE_MEDSAM_DEVICE", "auto").lower())

    # Foundation MedSAM ViT-B (read-only)
    medsam_repo_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("MEDSAM_REPO_DIR", str(REPO_ROOT / "external" / "MedSAM")))
    )
    medsam_ckpt_path: Path = field(
        default_factory=lambda: Path(os.environ.get("MEDSAM_CKPT_PATH", str(REPO_ROOT / "weights" / "medsam_vit_b.pth")))
    )

    # Organ checkpoint roots (portable relative defaults; override via env vars)
    cardiac_checkpoints_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("CARDIAC_CHECKPOINTS_DIR", str(REPO_ROOT / "weights" / "cardiac")))
    )
    prostate_checkpoints_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("PROSTATE_CHECKPOINTS_DIR", str(REPO_ROOT / "weights" / "prostate")))
    )
    prostate_calibration_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("PROSTATE_CALIBRATION_DIR", str(REPO_ROOT / "configs" / "calibration_v2"))
        )
    )

    # Registry & runtime storage
    registry_path: Path = field(
        default_factory=lambda: Path(os.environ.get("SAFE_MEDSAM_REGISTRY_PATH", str(REPO_ROOT / "configs" / "model_registry.json")))
    )
    runtime_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("SAFE_MEDSAM_RUNTIME_DIR", str(REPO_ROOT / "runtime")))
    )

    # Default model IDs (fixed, non-cherry-picked demonstration defaults)
    default_cardiac_model_id: str = field(
        default_factory=lambda: os.environ.get("SAFE_MEDSAM_DEFAULT_CARDIAC_MODEL", "cardiac.mnms.v1.fold_D.seed42")
    )
    default_prostate_model_id: str = field(
        default_factory=lambda: os.environ.get("SAFE_MEDSAM_DEFAULT_PROSTATE_MODEL", "prostate.v2.BIDMC")
    )

    # Safety & resource limits
    max_upload_bytes: int = field(default_factory=lambda: int(os.environ.get("SAFE_MEDSAM_MAX_UPLOAD_MB", "256")) * 1024 * 1024)
    max_decompressed_bytes: int = field(
        default_factory=lambda: int(os.environ.get("SAFE_MEDSAM_MAX_DECOMPRESSED_MB", "512")) * 1024 * 1024
    )
    max_queue_size: int = field(default_factory=lambda: int(os.environ.get("SAFE_MEDSAM_MAX_QUEUE_SIZE", "4")))
    queue_timeout_sec: float = field(default_factory=lambda: float(os.environ.get("SAFE_MEDSAM_QUEUE_TIMEOUT_SEC", "300")))
    session_ttl_sec: int = field(default_factory=lambda: int(os.environ.get("SAFE_MEDSAM_SESSION_TTL_SEC", "3600")))
    verify_checksums: bool = field(
        default_factory=lambda: os.environ.get("SAFE_MEDSAM_VERIFY_CHECKSUMS", "true").lower() in ("1", "true", "yes")
    )
    min_free_vram_mib: int = field(default_factory=lambda: int(os.environ.get("SAFE_MEDSAM_MIN_FREE_VRAM_MIB", "400")))

    # CORS for future React/Next.js frontend
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_csv(
            os.environ.get("SAFE_MEDSAM_CORS_ORIGINS", ""),
            [
                "http://localhost:3000",
                "http://127.0.0.1:3000",
                "http://localhost:5173",
                "http://127.0.0.1:5173",
            ],
        )
    )

    @property
    def uploads_dir(self) -> Path:
        return self.runtime_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.runtime_dir / "results"

    @property
    def logs_dir(self) -> Path:
        return self.runtime_dir / "logs"

    def ensure_runtime_dirs(self) -> None:
        for d in (self.uploads_dir, self.results_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Instantiate Settings from current environment variables."""
    return Settings()
