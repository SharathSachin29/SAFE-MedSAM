"""Unified inference facade for the isolated prostate V1/V2 frozen engine (B0–B8)."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.exceptions import GPUMemoryError, ValidationError
from backend.core.gpu_manager import GPUFoundationManager, release_cuda_cache
from backend.core.model_registry import ModelRegistry
from backend.engines.prostate.adaptation import (
    binary_entropy_map,
    restore_state,
    snapshot_state,
    verify_exact_restore,
)
from backend.engines.prostate.arch import (
    CoarseProstateUNet,
    ResidualBottleneckAdapter,
    decode_prostate_with_adapter,
)
from backend.engines.prostate.loader import load_prostate_bundle
from backend.engines.prostate.preprocessing import (
    PROSTATE_LABEL_MAP,
    ProstateSliceContext,
    extract_prostate_box,
    generate_perturbed_boxes_1024,
    interpolate_volume_boxes_l5,
    load_prostate_slice,
    normalize_prostate_slice,
    prepare_prostate_locator_input,
    preprocess_prostate_for_medsam,
    scale_box_to_1024,
)
from backend.engines.prostate.safety import (
    evaluate_b5_b6_rule,
    evaluate_b7_catastrophe,
    evaluate_b8_risk,
)


class ProstateEngine:
    """Isolated prostate V1/V2 engine supporting B0..B8 on whole_gland."""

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
        self._adapter: Optional[ResidualBottleneckAdapter] = None
        self._source_snap: Optional[Dict[str, torch.Tensor]] = None
        self._locator: Optional[CoarseProstateUNet] = None
        self._cal: Optional[Dict[str, Any]] = None
        self._verified_hashes: Dict[str, str] = {}

    def load_model(self, entry: Dict[str, Any]) -> None:
        if self.loaded_model_id == entry["model_id"] and self._adapter is not None:
            return
        self.unload()
        self.foundation.load()
        adapter, locator, cal, verified_hashes = load_prostate_bundle(
            entry=entry,
            registry=self.registry,
            verifier=self.verifier,
            device=self.foundation.device,
        )
        self._adapter = adapter
        self._source_snap = snapshot_state(adapter)
        self._locator = locator
        self._cal = cal
        self._verified_hashes = verified_hashes
        self.loaded_model_id = entry["model_id"]

    def unload(self) -> None:
        self.loaded_model_id = None
        self._adapter = None
        self._source_snap = None
        self._locator = None
        self._cal = None
        self._verified_hashes = {}

    def _run_locator(
        self,
        slice_hw: np.ndarray,
        *,
        largest_cc: bool = False,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        assert self._locator is not None
        hw = (int(slice_hw.shape[0]), int(slice_hw.shape[1]))
        inp = prepare_prostate_locator_input(slice_hw, size=128)
        with torch.no_grad():
            prob = torch.sigmoid(self._locator(torch.from_numpy(inp).to(self.foundation.device)))[0, 0].float().cpu().numpy()
        box = extract_prostate_box(prob, hw, threshold=0.35, min_area=20, pad=12, largest_cc=largest_cc)
        conf = float(np.quantile(prob, 0.98))
        return box, conf

    def _run_volume_locator_l5(
        self,
        nifti_path: Path,
        ctx: ProstateSliceContext,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float, str]:
        """Research-only P8 L5 volume-context locator operating strictly on one uploaded volume."""
        import nibabel as nib

        assert self._locator is not None
        nii = nib.load(str(nifti_path))
        arr_orig = np.asarray(nii.dataobj, dtype=np.float32)
        orig_ornt = nib.orientations.io_orientation(nii.affine)
        canon_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
        canon_vol = nib.orientations.apply_orientation(arr_orig, nib.orientations.ornt_transform(orig_ornt, canon_ornt))

        nz = int(canon_vol.shape[2])
        hw = (int(canon_vol.shape[0]), int(canon_vol.shape[1]))
        raw_boxes: List[Optional[Tuple[int, int, int, int]]] = []
        confs: List[float] = []
        for z in range(nz):
            sl = np.ascontiguousarray(canon_vol[:, :, z], dtype=np.float32)
            b, c = self._run_locator(sl, largest_cc=True)
            raw_boxes.append(b)
            confs.append(c)

        l5_boxes = interpolate_volume_boxes_l5(raw_boxes, max_gap=2)
        zi = int(ctx.slice_index_used)
        src = "l5_interpolated" if (raw_boxes[zi] is None and l5_boxes[zi] is not None) else (
            "l5_suppressed_outlier" if (raw_boxes[zi] is not None and l5_boxes[zi] is None) else "l5_kept_l3"
        )
        return l5_boxes[zi], confs[zi], src

    def _resolve_auto_box(
        self,
        nifti_path: Path,
        ctx: ProstateSliceContext,
        localization_mode: str,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float, str, List[str]]:
        if localization_mode == "L0":
            box, conf = self._run_locator(ctx.slice_hw, largest_cc=False)
            return box, conf, "automatic_locator", []
        if localization_mode == "L3":
            box, conf = self._run_locator(ctx.slice_hw, largest_cc=True)
            return (
                box,
                conf,
                "automatic_locator_L3_largest_cc",
                ["Research-only localization_mode=L3 (single-slice largest CC). Exploratory SAML evidence; not yet externally validated."],
            )
        if localization_mode == "L5":
            box, conf, src_tag = self._run_volume_locator_l5(nifti_path, ctx)
            return (
                box,
                conf,
                f"automatic_locator_L5_{src_tag}",
                ["Research-only localization_mode=L5 (volume-context longest-run + gap<=2 interpolation on this single volume only). Exploratory SAML evidence; not yet externally validated."],
            )
        raise ValidationError(
            f"Unsupported prostate localization_mode '{localization_mode}'. Allowed: L0, L3, L5.",
            code="unsupported_localization_mode",
        )

    def localize(
        self,
        nifti_path: Path,
        *,
        entry: Dict[str, Any],
        slice_index: Optional[int],
        frame_index: int = 0,
        localization_mode: str = "L0",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.load_model(entry)
        ctx = load_prostate_slice(nifti_path, slice_index=slice_index, frame_index=frame_index)
        hw = (int(ctx.slice_hw.shape[0]), int(ctx.slice_hw.shape[1]))
        box, conf, _src, loc_warnings = self._resolve_auto_box(nifti_path, ctx, localization_mode)
        detected = ["whole_gland"] if box is not None else []
        missing = [] if box is not None else ["whole_gland"]
        warnings = list(loc_warnings)
        if missing:
            warnings.append("Automatic localization did not detect prostate ROI on this slice.")
        return {
            "slice_index": ctx.slice_index_used,
            "frame_index": 0,
            "image_hw": list(hw),
            "localization_mode": localization_mode,
            "boxes_xyxy": {"whole_gland": [int(v) for v in box] if box is not None else None},
            "locator_confidences": {"whole_gland": round(conf, 4)},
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
        frame_index: int = 0,
        manual_box_xyxy: Optional[Sequence[float]] = None,
        seed: int = 42,
        localization_mode: str = "L0",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.load_model(entry)
        assert self._adapter is not None and self._source_snap is not None
        device = self.foundation.device
        medsam = self.foundation.load()
        self.foundation.assert_frozen()

        ctx: ProstateSliceContext = load_prostate_slice(nifti_path, slice_index=slice_index, frame_index=frame_index)
        hw = (int(ctx.slice_hw.shape[0]), int(ctx.slice_hw.shape[1]))
        loc_warnings: List[str] = []

        if manual_box_xyxy is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in manual_box_xyxy]
            x1, x2 = max(0, min(hw[1] - 1, x1)), max(1, min(hw[1], x2))
            y1, y2 = max(0, min(hw[0] - 1, y1)), max(1, min(hw[0], y2))
            if x2 <= x1 or y2 <= y1:
                raise ValidationError("Invalid manual_box_xyxy after clamping to slice bounds.", code="invalid_box")
            box: Optional[Tuple[int, int, int, int]] = (x1, y1, x2, y2)
            loc_conf = 1.0
            prompt_source = "manual_box"
        else:
            box, loc_conf, prompt_source, loc_warnings = self._resolve_auto_box(nifti_path, ctx, localization_mode)

        if box is None:
            empty = np.zeros(hw, dtype=np.uint8)
            return {
                "context": ctx,
                "mask_base": empty,
                "mask_adapted": empty,
                "mask_final": empty,
                "label_map": {str(k): v for k, v in PROSTATE_LABEL_MAP.items()},
                "prompt_source": prompt_source,
                "boxes_xyxy": {"whole_gland": None},
                "fg_base": {"whole_gland": 0},
                "fg_final": {"whole_gland": 0},
                "adaptation_performed": False,
                "safety_decision": "skip",
                "safety_reasons": ["locator_did_not_detect_prostate_roi"],
                "rollback_verified": True,
                "per_structure_diagnostics": {"whole_gland": {"status": "SKIPPED_NO_AUTO_BOX", "locator_conf": round(loc_conf, 4)}},
                "checkpoint_identifiers": dict(self._verified_hashes),
                "warnings": list(loc_warnings) + ["Automatic localization failed to detect the prostate on this slice."],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        try:
            norm_u8 = normalize_prostate_slice(ctx.slice_hw, as_uint8=True)
            img_t = preprocess_prostate_for_medsam(norm_u8, target_size=1024, cast_uint8=True)
            with torch.no_grad():
                emb = medsam.image_encoder(img_t.to(device))

            b_1024 = scale_box_to_1024(box, hw[0], hw[1]).reshape(4).tolist()
            b_t = torch.tensor([b_1024], dtype=torch.float32, device=device)

            restore_state(self._adapter, self._source_snap)
            self._adapter.eval()

            if mode == "B0":
                zero_ad = ResidualBottleneckAdapter(256, 64, 8).to(device).eval()
                with torch.no_grad():
                    logits = decode_prostate_with_adapter(medsam, zero_ad, emb, b_t, hw)["logits"]
                    mask = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
                return {
                    "context": ctx,
                    "mask_base": mask,
                    "mask_adapted": mask,
                    "mask_final": mask,
                    "label_map": {str(k): v for k, v in PROSTATE_LABEL_MAP.items()},
                    "prompt_source": prompt_source,
                    "boxes_xyxy": {"whole_gland": [int(v) for v in box]},
                    "fg_base": {"whole_gland": int(mask.sum())},
                    "fg_final": {"whole_gland": int(mask.sum())},
                    "adaptation_performed": False,
                    "safety_decision": "not_run",
                    "safety_reasons": ["zero_shot_b0_mode"],
                    "rollback_verified": True,
                    "per_structure_diagnostics": {"whole_gland": {"status": "ZERO_SHOT_B0", "locator_conf": round(loc_conf, 4)}},
                    "checkpoint_identifiers": dict(self._verified_hashes),
                    "warnings": ["Zero-shot B0 uses frozen MedSAM ViT-B without trained prostate adapter."],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            with torch.no_grad():
                pre_out = decode_prostate_with_adapter(medsam, self._adapter, emb, b_t, hw)
                pre_probs_np = torch.sigmoid(pre_out["logits"])[0, 0].cpu().numpy()
            base_mask = (pre_probs_np > 0.5).astype(np.uint8)

            if mode == "B1":
                return {
                    "context": ctx,
                    "mask_base": base_mask,
                    "mask_adapted": base_mask,
                    "mask_final": base_mask,
                    "label_map": {str(k): v for k, v in PROSTATE_LABEL_MAP.items()},
                    "prompt_source": prompt_source,
                    "boxes_xyxy": {"whole_gland": [int(v) for v in box]},
                    "fg_base": {"whole_gland": int(base_mask.sum())},
                    "fg_final": {"whole_gland": int(base_mask.sum())},
                    "adaptation_performed": False,
                    "safety_decision": "not_run",
                    "safety_reasons": ["source_adapter_b1_no_tta"],
                    "rollback_verified": True,
                    "per_structure_diagnostics": {"whole_gland": {"status": "B1_NO_TTA", "locator_conf": round(loc_conf, 4)}},
                    "checkpoint_identifiers": dict(self._verified_hashes),
                    "warnings": [],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            # Episodic TTA (exact V1/V2 frozen parameters: 3 steps, lr=5e-4, AdamW)
            steps, lr = 3, 5e-4
            lam_e = 1.0 if mode != "B3" else 0.0
            lam_c = 1.0 if mode != "B2" else 0.0
            pert_boxes = generate_perturbed_boxes_1024(b_1024, num_perturbations=2, max_shift_frac=0.05, max_scale_frac=0.05, seed=seed)
            pert_ts = [torch.tensor([list(pb)], dtype=torch.float32, device=device) for pb in pert_boxes]

            params = list(self._adapter.parameters())
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
            opt_snap = copy.deepcopy(opt.state_dict())
            anchors = [p.detach().clone() for p in params]

            losses_finite = True
            is_finite = True
            grad_norm_val = 0.0

            def _measure() -> Tuple[torch.Tensor, float, float]:
                p = torch.sigmoid(decode_prostate_with_adapter(medsam, self._adapter, emb, b_t, hw)["logits"])
                ent = float(binary_entropy_map(p).mean().item())
                dis = float(
                    torch.stack([
                        (torch.sigmoid(decode_prostate_with_adapter(medsam, self._adapter, emb, pb, hw)["logits"]) - p).square().mean()
                        for pb in pert_ts
                    ]).mean().item()
                )
                return p, ent, dis

            try:
                with torch.no_grad():
                    _, pre_ent, pre_dis = _measure()

                self._adapter.train(True)
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    p = torch.sigmoid(decode_prostate_with_adapter(medsam, self._adapter, emb, b_t, hw)["logits"])
                    loss = torch.zeros((), device=device, dtype=p.dtype)
                    if lam_e > 0:
                        loss = loss + lam_e * binary_entropy_map(p).mean()
                    if lam_c > 0:
                        cons = torch.stack([
                            (torch.sigmoid(decode_prostate_with_adapter(medsam, self._adapter, emb, pb, hw)["logits"]) - p).square().mean()
                            for pb in pert_ts
                        ]).mean()
                        loss = loss + lam_c * cons
                    if not torch.isfinite(loss):
                        losses_finite = False
                        is_finite = False
                        break
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                    grad_norm_val = float(gn.item()) if torch.is_tensor(gn) else float(gn)
                    if not math.isfinite(grad_norm_val):
                        is_finite = False
                        break
                    opt.step()

                self._adapter.eval()
                with torch.no_grad():
                    post_probs_t, post_ent, post_dis = _measure()
                    params_finite = all(bool(torch.isfinite(v).all()) for v in params)
                    is_finite = is_finite and bool(torch.isfinite(post_probs_t).all()) and params_finite
                    drift = float(sum((v.float() - a.float()).square().sum() for v, a in zip(params, anchors)).sqrt().item())

                cand_mask = (post_probs_t[0, 0].cpu().numpy() > 0.5).astype(np.uint8) if is_finite else base_mask.copy()
                inter = int(np.logical_and(base_mask > 0, cand_mask > 0).sum())
                union = int((base_mask > 0).sum() + (cand_mask > 0).sum())
                pre_post_dice = (2.0 * inter / float(union)) if union > 0 else 1.0
                pre_fg = float((base_mask > 0).mean())
                post_fg = float((cand_mask > 0).mean())
                rel_fg = abs(post_fg - pre_fg) / max(pre_fg, 1e-6) if (pre_fg > 0 or post_fg > 0) else 0.0

                features: Dict[str, Any] = {
                    "is_finite": bool(is_finite),
                    "losses_finite": bool(losses_finite),
                    "has_invalid_adapter_params": bool(not params_finite),
                    "pre_is_empty": bool(int(base_mask.sum()) == 0),
                    "post_is_empty": bool(int(cand_mask.sum()) == 0),
                    "locator_conf": float(loc_conf),
                    "entropy_pre": float(pre_ent),
                    "entropy": float(post_ent),
                    "entropy_delta": float(post_ent - pre_ent),
                    "relative_entropy_delta": float((post_ent - pre_ent) / max(pre_ent, 1e-6)),
                    "prompt_disagreement_pre": float(pre_dis),
                    "prompt_disagreement": float(post_dis),
                    "prompt_delta": float(post_dis - pre_dis),
                    "pre_fg_ratio": float(pre_fg),
                    "post_fg_ratio": float(post_fg),
                    "relative_fg_change": float(rel_fg),
                    "pre_post_dice": float(pre_post_dice),
                    "disagreement": float(1.0 - pre_post_dice),
                    "drift": float(drift),
                    "gradient_norm": float(grad_norm_val),
                }

                sp_cal = (self._cal or {}).get("source_predicted", {})
                if mode in ("B2", "B3", "B4"):
                    action, reasons = "accept", ["ungated_tta_mode"]
                elif mode == "B5":
                    action, reasons = evaluate_b5_b6_rule(features, {})
                elif mode == "B6":
                    action, reasons = evaluate_b5_b6_rule(features, sp_cal.get("B6_thresholds", {}))
                elif mode == "B7":
                    action, reasons = evaluate_b7_catastrophe(features, sp_cal.get("B7_thresholds", {}))
                elif mode == "B8":
                    if "B8_config" in sp_cal:
                        action, reasons = evaluate_b8_risk(features, sp_cal["B8_config"])
                    else:
                        action, reasons = "skip", ["b8_calibration_missing"]
                else:
                    action, reasons = "skip", ["unknown_gate"]

                final_mask = cand_mask if action == "accept" else base_mask
                clean_feats = {
                    k: round(float(v), 6)
                    for k, v in features.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                }
            finally:
                restore_state(self._adapter, self._source_snap)
                opt.load_state_dict(copy.deepcopy(opt_snap))
                opt.zero_grad(set_to_none=True)
                self._adapter.eval()
                if not verify_exact_restore(self._adapter, self._source_snap):
                    raise RuntimeError("CRITICAL: Prostate exact adapter rollback failed!")
                rollback_ok = True
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                release_cuda_cache(device)
                raise GPUMemoryError("CUDA out of memory during prostate inference.", detail={"error": str(exc)}) from exc
            raise

        self.foundation.assert_frozen()
        warnings = list(loc_warnings)
        if mode == "B8":
            warnings.append(
                "Note: b8_risk_score is a standardized linear z-score (compared directly to b8_risk_threshold). "
                "b8_risk_display_sigmoid is an uncalibrated display value only, NOT a probability of harm. "
                "Across the 6-site LOSO benchmark, B8 showed weak cross-site discrimination (mean outer-site AUROC 0.5153)."
            )
        return {
            "context": ctx,
            "mask_base": base_mask,
            "mask_adapted": cand_mask,
            "mask_final": final_mask,
            "label_map": {str(k): v for k, v in PROSTATE_LABEL_MAP.items()},
            "prompt_source": prompt_source,
            "localization_mode": localization_mode,
            "boxes_xyxy": {"whole_gland": [int(v) for v in box]},
            "fg_base": {"whole_gland": int(base_mask.sum())},
            "fg_final": {"whole_gland": int(final_mask.sum())},
            "adaptation_performed": True,
            "safety_decision": action,
            "safety_reasons": reasons,
            "rollback_verified": rollback_ok,
            "per_structure_diagnostics": {"whole_gland": clean_feats},
            "checkpoint_identifiers": dict(self._verified_hashes),
            "warnings": warnings,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
