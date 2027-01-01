"""Unified inference facade for the isolated cardiac M&Ms V1 engine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.exceptions import GPUMemoryError, ValidationError
from backend.core.gpu_manager import GPUFoundationManager, release_cuda_cache
from backend.core.model_registry import ModelRegistry
from backend.engines.cardiac.adaptation import CardiacTTAConfig, run_cardiac_episodic_tta
from backend.engines.cardiac.arch import CoarseCardiacUNet, SafeMedSAMAdapterModel
from backend.engines.cardiac.loader import load_cardiac_bundle
from backend.engines.cardiac.preprocessing import (
    CARDIAC_LABEL_MAP,
    CARDIAC_STRUCTS,
    CardiacSliceContext,
    extract_box_from_prob,
    load_cardiac_slice,
    normalize_cardiac_slice,
    prepare_locator_input,
    preprocess_slice_medsam_gpu,
    scale_box_to_1024,
)
from backend.engines.cardiac.safety import summarize_cardiac_safety


class CardiacEngine:
    """Isolated cardiac M&Ms V1 engine supporting LV, MYO, and RV."""

    def __init__(
        self,
        foundation: GPUFoundationManager,
        registry: ModelRegistry,
        verifier: CheckpointVerifier,
    ) -> None:
        self.foundation = foundation
        self.registry = registry
        self.verifier = verifier
        self.loaded_model_id: Optional[str] = None
        self._locator: Optional[CoarseCardiacUNet] = None
        self._adapters: Dict[str, SafeMedSAMAdapterModel] = {}
        self._verified_hashes: Dict[str, str] = {}

    def load_model(self, entry: Dict[str, Any]) -> None:
        if self.loaded_model_id == entry["model_id"] and self._locator is not None:
            return
        self.unload()
        medsam = self.foundation.load()
        locator, adapters, verified_hashes = load_cardiac_bundle(
            entry=entry,
            medsam_model=medsam,
            registry=self.registry,
            verifier=self.verifier,
            device=self.foundation.device,
        )
        self._locator = locator
        self._adapters = adapters
        self._verified_hashes = verified_hashes
        self.loaded_model_id = entry["model_id"]

    def unload(self) -> None:
        self.loaded_model_id = None
        self._locator = None
        self._adapters = {}
        self._verified_hashes = {}

    def localize(
        self,
        nifti_path: Path,
        *,
        entry: Dict[str, Any],
        slice_index: Optional[int],
        frame_index: int,
        structures: Sequence[str],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.load_model(entry)
        assert self._locator is not None
        ctx = load_cardiac_slice(nifti_path, frame_index=frame_index, slice_index=slice_index)
        hw = (int(ctx.slice_hw.shape[0]), int(ctx.slice_hw.shape[1]))
        inp_loc = prepare_locator_input(ctx.slice_hw)
        with torch.no_grad():
            lp = torch.sigmoid(self._locator(torch.from_numpy(inp_loc).to(self.foundation.device)))[0].cpu().numpy()

        boxes: Dict[str, Optional[List[int]]] = {}
        confs: Dict[str, float] = {}
        detected: List[str] = []
        missing: List[str] = []
        for ci, name in enumerate(("LV", "MYO", "RV")):
            if name not in structures:
                continue
            bx = extract_box_from_prob(lp[ci], hw, threshold=0.35, min_area=8, pad_px=6)
            boxes[name] = [int(v) for v in bx] if bx is not None else None
            confs[name] = round(float(np.mean(lp[ci][lp[ci] > 0.35])) if np.any(lp[ci] > 0.35) else 0.0, 4)
            (detected if bx is not None else missing).append(name)

        warnings = [f"Localization failed for structure(s): {missing}"] if missing else []
        return {
            "slice_index": ctx.slice_index_used,
            "frame_index": ctx.frame_used,
            "image_hw": list(hw),
            "boxes_xyxy": boxes,
            "locator_confidences": confs,
            "detected_structures": detected,
            "missing_structures": missing,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "warnings": warnings,
        }

    def segment(
        self,
        nifti_path: Path,
        *,
        entry: Dict[str, Any],
        mode: str,
        slice_index: Optional[int],
        frame_index: int,
        structures: Sequence[str],
        manual_box_xyxy: Optional[Sequence[float]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.load_model(entry)
        assert self._locator is not None
        device = self.foundation.device
        ctx: CardiacSliceContext = load_cardiac_slice(nifti_path, frame_index=frame_index, slice_index=slice_index)
        hw = (int(ctx.slice_hw.shape[0]), int(ctx.slice_hw.shape[1]))

        # Automatic localization (strictly label-free)
        inp_loc = prepare_locator_input(ctx.slice_hw)
        with torch.no_grad():
            lp = torch.sigmoid(self._locator(torch.from_numpy(inp_loc).to(device)))[0].cpu().numpy()

        probs_loc = np.stack([cv2.resize(lp[c], (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR) for c in range(3)], axis=0)
        auto_boxes: Dict[str, Optional[Tuple[int, int, int, int]]] = {
            name: extract_box_from_prob(lp[c], hw, threshold=0.35, min_area=8, pad_px=6)
            for c, name in enumerate(("LV", "MYO", "RV"))
        }
        loc_confs = {
            name: float(np.mean(lp[c][lp[c] > 0.35])) if np.any(lp[c] > 0.35) else 0.0
            for c, name in enumerate(("LV", "MYO", "RV"))
        }

        if manual_box_xyxy is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in manual_box_xyxy]
            x1, x2 = max(0, min(hw[1] - 1, x1)), max(1, min(hw[1], x2))
            y1, y2 = max(0, min(hw[0] - 1, y1)), max(1, min(hw[0], y2))
            if x2 <= x1 or y2 <= y1:
                raise ValidationError("Invalid manual_box_xyxy after clamping to slice bounds.", code="invalid_box")
            boxes_use: Dict[str, Optional[Tuple[int, int, int, int]]] = {n: (x1, y1, x2, y2) for n in ("LV", "MYO", "RV")}
            prompt_source = "manual_box"
        else:
            boxes_use = auto_boxes
            prompt_source = "automatic_locator"

        masks_base = np.zeros((3, hw[0], hw[1]), dtype=np.uint8)
        masks_final = np.zeros((3, hw[0], hw[1]), dtype=np.uint8)
        per_struct_diag: Dict[str, Any] = {}
        warnings: List[str] = []
        rollbacks: List[bool] = []
        any_catastrophic = False

        if mode == "locator":
            for ci, (_, name) in enumerate(CARDIAC_STRUCTS):
                if name not in structures:
                    continue
                pm = (probs_loc[ci] > 0.5).astype(np.uint8)
                masks_base[ci] = pm
                masks_final[ci] = pm
                per_struct_diag[name] = {
                    "status": "LOCATOR_ONLY" if boxes_use[name] is not None else "SKIPPED_NO_AUTO_BOX",
                    "locator_conf": round(loc_confs[name], 4),
                    "foreground_pixels": int(pm.sum()),
                }
            return {
                "context": ctx,
                "masks_base": masks_base,
                "masks_final": masks_final,
                "label_map": {str(k): v for k, v in CARDIAC_LABEL_MAP.items()},
                "prompt_source": prompt_source,
                "boxes_xyxy": {n: list(boxes_use[n]) if boxes_use[n] is not None else None for n in structures},
                "fg_base": {n: int(masks_base[c].sum()) for c, n in enumerate(("LV", "MYO", "RV")) if n in structures},
                "fg_final": {n: int(masks_final[c].sum()) for c, n in enumerate(("LV", "MYO", "RV")) if n in structures},
                "adaptation_performed": False,
                "safety_decision": "not_run_locator_only",
                "safety_reasons": [],
                "rollback_verified": True,
                "per_structure_diagnostics": per_struct_diag,
                "checkpoint_identifiers": dict(self._verified_hashes),
                "warnings": ["Locator preview only (MedSAM ViT-B not invoked)."],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        enable_tta = (mode == "M5_TTA")
        try:
            medsam = self.foundation.load()
            self.foundation.assert_frozen()
            img_u8 = normalize_cardiac_slice(ctx.slice_hw, as_uint8=True)
            inp_1024 = preprocess_slice_medsam_gpu(img_u8, device=device)
            with torch.no_grad():
                if device.startswith("cuda"):
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        emb = medsam.image_encoder(inp_1024).detach().float()
                else:
                    emb = medsam.image_encoder(inp_1024).detach().float()

            tta_cfg = CardiacTTAConfig(
                name="M5_roi_combined",
                num_steps=1,
                lr=1e-4,
                lambda_entropy=1.0,
                lambda_consistency=1.0,
                roi_aware=True,
                seed=seed,
            )

            for ci, (_, name) in enumerate(CARDIAC_STRUCTS):
                if name not in structures:
                    continue
                bx = boxes_use[name]
                if bx is None:
                    per_struct_diag[name] = {
                        "status": "SKIPPED_NO_AUTO_BOX",
                        "locator_conf": round(loc_confs[name], 4),
                    }
                    warnings.append(f"Automatic localization failed for {name}; structure skipped (not segmented).")
                    continue

                model = self._adapters[name]
                b1024 = scale_box_to_1024(bx, hw)
                if enable_tta:
                    out = run_cardiac_episodic_tta(
                        model=model,
                        image_embedding=emb,
                        box_1024=b1024,
                        orig_hw=hw,
                        locator_conf=loc_confs[name],
                        cfg=tta_cfg,
                        episode_id=ci,
                        compute_risk_features=True,
                    )
                    masks_base[ci] = out["base_mask"].astype(np.uint8)
                    masks_final[ci] = out["cand_mask"].astype(np.uint8)
                    rollbacks.append(bool(out["rollback_verified"]))
                    cat = bool(out["catastrophic"])
                    any_catastrophic = any_catastrophic or cat
                    feats = out["features"]
                    per_struct_diag[name] = {
                        "status": "ADAPTED_CANDIDATE" if not cat else "CATASTROPHIC_FLAGGED",
                        "catastrophic_guard": cat,
                        "rollback_verified": bool(out["rollback_verified"]),
                        "locator_conf": round(float(feats["locator_conf"]), 4),
                        "prompt_stability": round(float(feats["prompt_stability"]), 4),
                        "area_change": round(float(feats["area_change"]), 4),
                        "mask_disagreement": round(float(feats["mask_disagreement"]), 4),
                        "post_entropy": round(float(feats["post_entropy"]), 4),
                        "pre_entropy": round(float(feats["pre_entropy"]), 4),
                        "entropy_delta": round(float(feats["entropy_delta"]), 4),
                        "param_drift": round(float(feats["param_drift"]), 6),
                        "shape_consistency": round(float(feats["shape_consistency"]), 4),
                        "tta_latency_ms": round(float(out["latency_s"]) * 1000.0, 1),
                    }
                else:
                    model.eval()
                    with torch.no_grad():
                        bt = torch.tensor([b1024], device=device, dtype=torch.float32)
                        logits = model.forward_from_embeddings(emb, bt, output_size=hw)
                        pm = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
                    masks_base[ci] = pm
                    masks_final[ci] = pm
                    rollbacks.append(True)
                    per_struct_diag[name] = {
                        "status": "M1_NO_TTA",
                        "locator_conf": round(loc_confs[name], 4),
                        "foreground_pixels": int(pm.sum()),
                    }
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                release_cuda_cache(device)
                raise GPUMemoryError("CUDA out of memory during cardiac inference.", detail={"error": str(exc)}) from exc
            raise

        self.foundation.assert_frozen()
        if enable_tta:
            safety_decision, safety_reasons = summarize_cardiac_safety(any_catastrophic, per_struct_diag)
            warnings.append(
                "Cardiac M8 logistic gate is omitted from online auto-accept per V1 3-seed validation; "
                "inspect prompt_stability, area_change, and mask_disagreement directly."
            )
        else:
            safety_decision, safety_reasons = "not_run", ["tta_disabled_m1_baseline"]

        return {
            "context": ctx,
            "masks_base": masks_base,
            "masks_final": masks_final,
            "label_map": {str(k): v for k, v in CARDIAC_LABEL_MAP.items()},
            "prompt_source": prompt_source,
            "boxes_xyxy": {n: list(boxes_use[n]) if boxes_use[n] is not None else None for n in structures},
            "fg_base": {n: int(masks_base[c].sum()) for c, n in enumerate(("LV", "MYO", "RV")) if n in structures},
            "fg_final": {n: int(masks_final[c].sum()) for c, n in enumerate(("LV", "MYO", "RV")) if n in structures},
            "adaptation_performed": enable_tta and any(boxes_use[n] is not None for n in structures),
            "safety_decision": safety_decision,
            "safety_reasons": safety_reasons,
            "rollback_verified": all(rollbacks) if rollbacks else True,
            "per_structure_diagnostics": per_struct_diag,
            "checkpoint_identifiers": dict(self._verified_hashes),
            "warnings": warnings,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
