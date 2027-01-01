"""Shared frozen MedSAM ViT-B GPU lifecycle and VRAM telemetry manager."""

from __future__ import annotations

import gc
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.config import Settings
from backend.core.exceptions import CheckpointError, GPUMemoryError

logger = logging.getLogger("safe_medsam.gpu")

EXPECTED_MEDSAM_VIT_B_BYTES = 375049145
EXPECTED_MEDSAM_VIT_B_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
EXPECTED_FROZEN_PARAMS = 93735472


def resolve_device(preference: str = "auto") -> str:
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise GPUMemoryError("CUDA device was explicitly requested but is unavailable.", code="cuda_unavailable")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_vram_stats(device: str) -> Dict[str, Any]:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return {
            "cuda_available": torch.cuda.is_available(),
            "device": device,
            "gpu_name": None,
            "allocated_mib": 0.0,
            "reserved_mib": 0.0,
            "peak_allocated_mib": 0.0,
            "peak_reserved_mib": 0.0,
            "free_mib": None,
            "total_mib": None,
        }
    free_b, total_b = torch.cuda.mem_get_info()
    return {
        "cuda_available": True,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0),
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024**2), 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
        "free_mib": round(free_b / (1024**2), 2),
        "total_mib": round(total_b / (1024**2), 2),
    }


def release_cuda_cache(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class GPUFoundationManager:
    """Manages a single read-only frozen MedSAM ViT-B backbone shared across organs.

    Architecture compatibility is strictly verified: both cardiac (SAFE-MedSAM-MnMs V1)
    and prostate (SAFE-MedSAM V1/V2) use the exact same frozen MedSAM ViT-B weights
    (375,049,145 bytes, SHA-256 verified) with zero gradient flow into backbone weights.
    """

    def __init__(self, settings: Settings, verifier: CheckpointVerifier) -> None:
        self.settings = settings
        self.verifier = verifier
        self.device = resolve_device(settings.device_preference)
        self._lock = threading.Lock()
        self._model: Optional[nn.Module] = None
        self._verified_sha256: Optional[str] = None
        self._param_count: int = 0
        self._load_count: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> nn.Module:
        with self._lock:
            if self._model is not None:
                return self._model

            repo = self.settings.medsam_repo_dir.resolve()
            ckpt = self.settings.medsam_ckpt_path.resolve()
            if not repo.is_dir():
                raise CheckpointError(
                    "Upstream MedSAM repository directory is missing.",
                    code="medsam_repo_missing",
                    status_code=503,
                    detail={"env_var": "MEDSAM_REPO_DIR"},
                )

            # Verify exact byte size & SHA-256 BEFORE allocating GPU memory
            digest = self.verifier.verify_file(
                ckpt,
                expected_sha256=EXPECTED_MEDSAM_VIT_B_SHA256,
                expected_bytes=EXPECTED_MEDSAM_VIT_B_BYTES,
                label="medsam_vit_b foundation checkpoint",
            )

            # Check free VRAM safety floor before loading backbone onto GPU
            if self.device.startswith("cuda") and torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                free_mib = free_b / (1024**2)
                if free_mib < self.settings.min_free_vram_mib:
                    raise GPUMemoryError(
                        f"Insufficient free GPU memory ({free_mib:.0f} MiB free; minimum required {self.settings.min_free_vram_mib} MiB).",
                        code="insufficient_vram",
                        detail={"free_mib": round(free_mib, 2), "min_required_mib": self.settings.min_free_vram_mib},
                    )

            repo_str = str(repo)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)
            from segment_anything import sam_model_registry  # type: ignore

            try:
                model = sam_model_registry["vit_b"](checkpoint=str(ckpt))
                model = model.to(self.device).eval()
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    release_cuda_cache(self.device)
                    raise GPUMemoryError("CUDA out of memory while loading MedSAM ViT-B.", detail={"error": str(exc)}) from exc
                raise

            for p in model.parameters():
                p.requires_grad_(False)

            total_params = sum(p.numel() for p in model.parameters())
            self._model = model
            self._verified_sha256 = digest
            self._param_count = int(total_params)
            self._load_count += 1
            self.assert_frozen()
            logger.info("Loaded frozen MedSAM ViT-B on %s (params=%d, sha256=%s...)", self.device, total_params, digest[:12])
            return model

    def assert_frozen(self) -> None:
        if self._model is None:
            return
        trainable = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
        if trainable != 0:
            raise RuntimeError(f"CRITICAL: Frozen MedSAM backbone has {trainable} trainable parameters!")
        if self._model.training:
            self._model.eval()

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            release_cuda_cache(self.device)
            logger.info("Unloaded frozen MedSAM ViT-B from %s", self.device)

    def reset_peak_stats(self) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def status(self) -> Dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "device": self.device,
            "verified_sha256": self._verified_sha256,
            "expected_sha256": EXPECTED_MEDSAM_VIT_B_SHA256,
            "frozen_params": self._param_count if self.is_loaded else None,
            "load_count": self._load_count,
            "vram": get_vram_stats(self.device),
        }
