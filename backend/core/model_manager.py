"""Controlled dual-organ model lifecycle manager with single-active-organ switching."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.config import Settings
from backend.core.gpu_manager import GPUFoundationManager, get_vram_stats, release_cuda_cache
from backend.core.model_registry import ModelRegistry

logger = logging.getLogger("safe_medsam.model_manager")


class ModelManager:
    """Ensures only ONE organ's adapters/locators reside in GPU memory at a time.

    Switching sequence:
      1. Assert previous organ adapter state is clean / released.
      2. Release inactive organ GPU references + gc.collect() + CUDA synchronize/empty_cache().
      3. Record VRAM before/after switch.
      4. Load & verify target organ checkpoints against SHA-256 registry.
      5. Assert frozen MedSAM ViT-B integrity.
    """

    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        foundation: GPUFoundationManager,
        verifier: CheckpointVerifier,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.foundation = foundation
        self.verifier = verifier

        self._active_organ: Optional[str] = None
        self._active_model_id: Optional[str] = None
        self._switch_count: int = 0
        self._switch_history: List[Dict[str, Any]] = []

        # Lazy engine imports to keep startup clean & avoid cross-engine coupling
        from backend.engines.cardiac.inference import CardiacEngine
        from backend.engines.prostate.inference import ProstateEngine

        self.cardiac_engine = CardiacEngine(foundation=foundation, registry=registry, verifier=verifier)
        self.prostate_engine = ProstateEngine(foundation=foundation, registry=registry, verifier=verifier)

    def ensure_active(self, organ: str, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Switch to requested organ & model_id if needed, releasing the inactive organ first."""
        model_id = entry["model_id"]
        switched = False
        switch_ms = 0.0
        prev_organ = self._active_organ
        prev_model = self._active_model_id

        if self._active_organ != organ or self._active_model_id != model_id:
            t0 = time.perf_counter()
            switched = True
            vram_before = get_vram_stats(self.foundation.device)

            # Release inactive organ BEFORE allocating the new organ's tensors
            if organ == "cardiac":
                self.prostate_engine.unload()
                if self._active_model_id != model_id:
                    self.cardiac_engine.unload()
            else:
                self.cardiac_engine.unload()
                if self._active_model_id != model_id:
                    self.prostate_engine.unload()

            release_cuda_cache(self.foundation.device)
            self.foundation.assert_frozen()

            if organ == "cardiac":
                self.cardiac_engine.load_model(entry)
            else:
                self.prostate_engine.load_model(entry)

            self._active_organ = organ
            self._active_model_id = model_id
            self._switch_count += 1
            switch_ms = (time.perf_counter() - t0) * 1000.0
            vram_after = get_vram_stats(self.foundation.device)
            event = {
                "switch_index": self._switch_count,
                "from_organ": prev_organ,
                "from_model_id": prev_model,
                "to_organ": organ,
                "to_model_id": model_id,
                "switch_ms": round(switch_ms, 2),
                "vram_before_allocated_mib": vram_before["allocated_mib"],
                "vram_after_allocated_mib": vram_after["allocated_mib"],
            }
            self._switch_history.append(event)
            if len(self._switch_history) > 50:
                self._switch_history = self._switch_history[-50:]
            logger.info("Switched active engine: %s (%s) -> %s (%s) in %.1f ms", prev_organ, prev_model, organ, model_id, switch_ms)

        self.foundation.assert_frozen()
        return {"switched": switched, "switch_ms": round(switch_ms, 2), "previous_model_id": prev_model}

    def unload_all(self, *, unload_foundation: bool = False) -> Dict[str, Any]:
        """Release all organ adapters/locators and optionally the shared MedSAM backbone."""
        prev_organ = self._active_organ
        prev_model = self._active_model_id
        self.cardiac_engine.unload()
        self.prostate_engine.unload()
        self._active_organ = None
        self._active_model_id = None
        if unload_foundation:
            self.foundation.unload()
        else:
            release_cuda_cache(self.foundation.device)
        return {
            "unloaded_organ": prev_organ,
            "unloaded_model_id": prev_model,
            "foundation_unloaded": unload_foundation,
            "vram": get_vram_stats(self.foundation.device),
        }

    def status(self) -> Dict[str, Any]:
        return {
            "active_organ": self._active_organ,
            "active_model_id": self._active_model_id,
            "cardiac_loaded": self.cardiac_engine.loaded_model_id,
            "prostate_loaded": self.prostate_engine.loaded_model_id,
            "foundation": self.foundation.status(),
            "switch_count": self._switch_count,
            "recent_switches": self._switch_history[-10:],
        }
