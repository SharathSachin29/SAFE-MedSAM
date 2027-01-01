"""Strict portable model registry preventing cross-organ or checkpoint confusion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.config import Settings
from backend.core.exceptions import NotFoundError, ValidationError

ALLOWED_ORGANS = ("cardiac", "prostate")
ALLOWED_CARDIAC_STRUCTURES = ("LV", "MYO", "RV")
ALLOWED_PROSTATE_STRUCTURES = ("whole_gland",)


class ModelRegistry:
    """Loads sanitized portable model registry and resolves paths via Settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.registry_path.is_file():
            raise FileNotFoundError(f"Model registry missing: {settings.registry_path}")
        raw = json.loads(settings.registry_path.read_text(encoding="utf-8"))
        self.schema_version: str = raw.get("schema_version", "unknown")
        self.foundation: Dict[str, Any] = raw.get("foundation", {})
        self.defaults: Dict[str, str] = raw.get("defaults", {})
        self._models: Dict[str, Dict[str, Any]] = {}
        for entry in raw.get("models", []):
            mid = entry["model_id"]
            if mid in self._models:
                raise ValueError(f"Duplicate model_id in registry: {mid}")
            self._models[mid] = entry

    def list_models(self, organ: Optional[str] = None) -> List[Dict[str, Any]]:
        if organ is not None and organ not in ALLOWED_ORGANS:
            raise ValidationError(f"Unsupported organ '{organ}'. Allowed: {list(ALLOWED_ORGANS)}", code="invalid_organ")
        items = [m for m in self._models.values() if organ is None or m["organ"] == organ]
        return [self.public_view(m) for m in items]

    def get_model(self, model_id: Optional[str], *, organ: str) -> Dict[str, Any]:
        if organ not in ALLOWED_ORGANS:
            raise ValidationError(f"Unsupported organ '{organ}'. Allowed: {list(ALLOWED_ORGANS)}", code="invalid_organ")
        resolved_id = model_id or self.defaults.get(organ)
        if not resolved_id or resolved_id not in self._models:
            raise NotFoundError(
                f"Model '{resolved_id}' not found in registry.",
                code="model_not_found",
                detail={"requested_model_id": resolved_id, "organ": organ},
            )
        entry = self._models[resolved_id]
        if entry["organ"] != organ:
            raise ValidationError(
                f"Model '{resolved_id}' belongs to organ '{entry['organ']}', not '{organ}'. Cross-organ model selection is strictly forbidden.",
                code="cross_organ_mismatch",
                detail={"model_id": resolved_id, "model_organ": entry["organ"], "requested_organ": organ},
            )
        if entry.get("status") not in ("trained_verified", "trained_experimental"):
            raise ValidationError(
                f"Model '{resolved_id}' is not selectable for inference (status={entry.get('status')}).",
                code="model_unavailable",
            )
        return entry

    def validate_request(
        self,
        *,
        organ: str,
        model_id: Optional[str],
        mode: Optional[str],
        structures: Optional[List[str]] = None,
        structure: Optional[str] = None,
    ) -> tuple[Dict[str, Any], str, List[str]]:
        entry = self.get_model(model_id, organ=organ)

        if organ == "cardiac":
            if structure is not None:
                if structure not in ALLOWED_CARDIAC_STRUCTURES:
                    raise ValidationError(
                        f"Invalid cardiac structure '{structure}'. Allowed: {list(ALLOWED_CARDIAC_STRUCTURES)}.",
                        code="invalid_structure",
                    )
                selected_structs = [structure]
            elif structures:
                bad = [s for s in structures if s not in ALLOWED_CARDIAC_STRUCTURES]
                if bad:
                    raise ValidationError(
                        f"Invalid cardiac structure(s) {bad}. Allowed: {list(ALLOWED_CARDIAC_STRUCTURES)}.",
                        code="invalid_structure",
                    )
                # Preserve canonical order LV, MYO, RV without duplicates
                selected_structs = [s for s in ALLOWED_CARDIAC_STRUCTURES if s in structures]
            else:
                selected_structs = list(ALLOWED_CARDIAC_STRUCTURES)
        else:
            if structures is not None:
                bad = [s for s in structures if s not in ALLOWED_PROSTATE_STRUCTURES]
                if bad:
                    raise ValidationError(
                        f"Invalid prostate structure(s) {bad}. Allowed: {list(ALLOWED_PROSTATE_STRUCTURES)}.",
                        code="invalid_structure",
                    )
                selected_structs = list(ALLOWED_PROSTATE_STRUCTURES)
            elif structure is not None:
                if structure not in ALLOWED_PROSTATE_STRUCTURES:
                    raise ValidationError(
                        f"Invalid prostate structure '{structure}'. Allowed: {list(ALLOWED_PROSTATE_STRUCTURES)}.",
                        code="invalid_structure",
                    )
                selected_structs = [structure]
            else:
                selected_structs = ["whole_gland"]

        supported_modes = entry.get("supported_modes", [])
        chosen_mode = mode or entry.get("default_mode") or supported_modes[0]
        if chosen_mode not in supported_modes:
            raise ValidationError(
                f"Mode '{chosen_mode}' is not supported by '{entry['model_id']}'. Supported: {supported_modes}.",
                code="unsupported_mode",
                detail={"model_id": entry["model_id"], "requested_mode": chosen_mode, "supported_modes": supported_modes},
            )
        return entry, chosen_mode, selected_structs

    def resolve_cardiac_paths(self, entry: Dict[str, Any]) -> Dict[str, Path]:
        fold_dir = self.settings.cardiac_checkpoints_dir / entry["relative_dir"]
        return {
            "locator": fold_dir / entry["checkpoints"]["locator"]["filename"],
            "LV": fold_dir / entry["checkpoints"]["adapter_LV"]["filename"],
            "MYO": fold_dir / entry["checkpoints"]["adapter_MYO"]["filename"],
            "RV": fold_dir / entry["checkpoints"]["adapter_RV"]["filename"],
        }

    def resolve_prostate_paths(self, entry: Dict[str, Any]) -> Dict[str, Path]:
        base = self.settings.prostate_checkpoints_dir
        return {
            "adapter": base / entry["checkpoints"]["adapter"]["relative_path"],
            "locator": base / entry["checkpoints"]["locator"]["relative_path"],
            "calibration": self.settings.prostate_calibration_dir / entry["checkpoints"]["calibration"]["filename"],
        }

    def public_view(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        # Omit any local filesystem paths — expose only sanitized metadata & SHA-256 digests
        ckpts_public = {}
        for k, v in entry.get("checkpoints", {}).items():
            ckpts_public[k] = {
                "filename": v.get("filename") or Path(v.get("relative_path", "")).name,
                "sha256": v.get("sha256"),
                "bytes": v.get("bytes"),
            }
        return {
            "model_id": entry["model_id"],
            "organ": entry["organ"],
            "anatomical_structures": entry["anatomical_structures"],
            "architecture": entry["architecture"],
            "source_repository": entry["source_repository"],
            "source_version": entry["source_version"],
            "is_default": bool(entry.get("is_default", False)),
            "validation_status": entry["status"],
            "protocol": entry["protocol"],
            "supported_input_formats": entry["supported_input_formats"],
            "supported_modes": entry["supported_modes"],
            "default_mode": entry["default_mode"],
            "preprocessing": entry["preprocessing"],
            "adaptation": entry["adaptation"],
            "safety": entry["safety"],
            "checkpoints": ckpts_public,
            "known_limitations": entry["known_limitations"],
        }

    def checkpoint_availability(self, entry: Dict[str, Any]) -> Dict[str, bool]:
        if entry["organ"] == "cardiac":
            paths = self.resolve_cardiac_paths(entry)
        else:
            paths = self.resolve_prostate_paths(entry)
        return {k: p.is_file() for k, p in paths.items()}
