"""Cardiac M&Ms V1 label-free episodic adapter TTA (exact parity with SAFE-MedSAM-MnMs)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from backend.engines.cardiac.arch import SafeMedSAMAdapterModel

OPT_RNG_SALT = 1009
RISK_RNG_SALT = 7919


def binary_entropy_map(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = probs.clamp(min=eps, max=1.0 - eps)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))


def roi_weight_map(tensor: torch.Tensor, box_1024: Sequence[float], margin_px: float = 16.0) -> torch.Tensor:
    w = torch.zeros_like(tensor)
    h, v = tensor.shape[-2:]
    x1, y1, x2, y2 = box_1024
    ix1 = max(0, min(v - 1, int((x1 - margin_px) * v / 1024.0)))
    ix2 = max(ix1 + 1, min(v, math.ceil((x2 + margin_px) * v / 1024.0)))
    iy1 = max(0, min(h - 1, int((y1 - margin_px) * h / 1024.0)))
    iy2 = max(iy1 + 1, min(h, math.ceil((y2 + margin_px) * h / 1024.0)))
    w[..., iy1:iy2, ix1:ix2] = 1.0
    return w


def perturb_box_1024(
    box_1024: Sequence[float],
    max_shift_frac: float = 0.05,
    max_scale_frac: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> List[float]:
    if rng is None:
        rng = np.random.default_rng()
    x1, y1, x2, y2 = [float(v) for v in box_1024[:4]]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    dx = rng.uniform(-max_shift_frac, max_shift_frac) * bw
    dy = rng.uniform(-max_shift_frac, max_shift_frac) * bh
    sx = 1.0 + rng.uniform(-max_scale_frac, max_scale_frac)
    sy = 1.0 + rng.uniform(-max_scale_frac, max_scale_frac)
    nw = max(4.0, bw * sx)
    nh = max(4.0, bh * sy)
    nx1 = max(0.0, min(1020.0, cx + dx - 0.5 * nw))
    ny1 = max(0.0, min(1020.0, cy + dy - 0.5 * nh))
    nx2 = max(nx1 + 2.0, min(1024.0, cx + dx + 0.5 * nw))
    ny2 = max(ny1 + 2.0, min(1024.0, cy + dy + 0.5 * nh))
    return [nx1, ny1, nx2, ny2]


def dice_np(a: np.ndarray, b: np.ndarray) -> float:
    pa = a > 0
    pb = b > 0
    sa, sb = int(pa.sum()), int(pb.sum())
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return 0.0
    return float(2.0 * np.logical_and(pa, pb).sum() / (sa + sb))


def shape_consistency_score(mask: np.ndarray) -> float:
    m = mask > 0
    total = int(m.sum())
    if total == 0:
        return 0.0
    labeled, n_comp = ndimage.label(m)
    if n_comp <= 1:
        return 1.0
    sizes = ndimage.sum(m, labeled, range(1, n_comp + 1))
    return float(np.max(sizes) / total)


@dataclass(frozen=True)
class CardiacTTAConfig:
    name: str = "M5_roi_combined"
    num_steps: int = 1
    lr: float = 1e-4
    lambda_entropy: float = 1.0
    lambda_consistency: float = 1.0
    lambda_anchor: float = 0.0
    roi_aware: bool = True
    n_opt_perturb: int = 2
    n_risk_perturb: int = 4
    max_shift_frac: float = 0.05
    max_scale_frac: float = 0.05
    max_grad_norm: float = 1.0
    threshold: float = 0.5
    seed: int = 42


def run_cardiac_episodic_tta(
    *,
    model: SafeMedSAMAdapterModel,
    image_embedding: torch.Tensor,
    box_1024: Sequence[float],
    orig_hw: Tuple[int, int],
    locator_conf: float,
    cfg: CardiacTTAConfig,
    episode_id: int = 0,
    compute_risk_features: bool = True,
) -> Dict[str, Any]:
    """Run one strictly episodic cardiac adapter TTA step with bit-for-bit rollback."""
    t0 = time.perf_counter()
    device = image_embedding.device
    emb = image_embedding.detach().float()
    if emb.ndim == 3:
        emb = emb.unsqueeze(0)
    box_t = torch.tensor([list(box_1024)], device=device, dtype=torch.float32)

    source_snap = {k: v.detach().clone() for k, v in model.adapter.state_dict().items()}
    opt_rng = np.random.default_rng(cfg.seed * 100003 + episode_id * 31 + OPT_RNG_SALT)
    risk_rng = np.random.default_rng(cfg.seed * 100003 + episode_id * 31 + RISK_RNG_SALT)

    opt_boxes = [
        perturb_box_1024(box_1024, cfg.max_shift_frac, cfg.max_scale_frac, rng=opt_rng)
        for _ in range(cfg.n_opt_perturb)
    ]
    risk_boxes = [
        perturb_box_1024(box_1024, cfg.max_shift_frac, cfg.max_scale_frac, rng=risk_rng)
        for _ in range(cfg.n_risk_perturb)
    ]

    rollback_verified = False
    catastrophic = False
    try:
        model.eval()
        with torch.no_grad():
            base_logits_lr = model.forward_from_embeddings(emb, box_t, output_size=(256, 256))
            base_probs_lr = torch.sigmoid(base_logits_lr)
            roi_w = roi_weight_map(base_probs_lr, box_1024) if cfg.roi_aware else torch.ones_like(base_probs_lr)
            pre_ent = float((binary_entropy_map(base_probs_lr) * roi_w).sum() / roi_w.sum().clamp_min(1.0))
            base_logits_hw = F.interpolate(base_logits_lr, size=orig_hw, mode="bilinear", align_corners=False)
            base_probs_hw = torch.sigmoid(base_logits_hw)[0, 0].cpu().numpy()
            base_mask = (base_probs_hw > cfg.threshold).astype(np.uint8)

        optimizer = torch.optim.Adam(model.adapter.parameters(), lr=cfg.lr)
        last_grad_norm = 0.0
        final_loss = 0.0
        if cfg.num_steps > 0 and (cfg.lambda_entropy > 0 or cfg.lambda_consistency > 0):
            model.adapter.train()
            for _ in range(cfg.num_steps):
                optimizer.zero_grad(set_to_none=True)
                logits_lr = model.forward_from_embeddings(emb, box_t, output_size=(256, 256))
                probs_lr = torch.sigmoid(logits_lr)
                roi_w_s = roi_weight_map(probs_lr, box_1024) if cfg.roi_aware else torch.ones_like(probs_lr)
                denom = roi_w_s.sum().clamp_min(1.0)
                loss = torch.zeros((), device=device, dtype=torch.float32)
                if cfg.lambda_entropy > 0:
                    loss = loss + cfg.lambda_entropy * ((binary_entropy_map(probs_lr) * roi_w_s).sum() / denom)
                if cfg.lambda_consistency > 0 and opt_boxes:
                    c_terms = []
                    for ob in opt_boxes:
                        obt = torch.tensor([ob], device=device, dtype=torch.float32)
                        ql = model.forward_from_embeddings(emb, obt, output_size=(256, 256))
                        qp = torch.sigmoid(ql)
                        c_terms.append(((qp - probs_lr).square() * roi_w_s).sum() / denom)
                    loss = loss + cfg.lambda_consistency * torch.stack(c_terms).mean()
                if cfg.lambda_anchor > 0:
                    anch = torch.zeros((), device=device, dtype=torch.float32)
                    for name, param in model.adapter.named_parameters():
                        anch = anch + (param - source_snap[name]).square().sum()
                    loss = loss + cfg.lambda_anchor * anch
                if not torch.isfinite(loss):
                    catastrophic = True
                    break
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), cfg.max_grad_norm)
                last_grad_norm = float(gn.item()) if torch.isfinite(gn) else float("inf")
                if not math.isfinite(last_grad_norm):
                    catastrophic = True
                    break
                optimizer.step()
                final_loss = float(loss.item())

        model.eval()
        with torch.no_grad():
            sq_drift = 0.0
            for k, v in model.adapter.state_dict().items():
                if v.is_floating_point():
                    sq_drift += float((v.detach() - source_snap[k]).float().square().sum().item())
            param_drift = math.sqrt(sq_drift)

            cand_logits_lr = model.forward_from_embeddings(emb, box_t, output_size=(256, 256))
            if not torch.isfinite(cand_logits_lr).all():
                catastrophic = True
                cand_probs_hw = base_probs_hw.copy()
                cand_mask = base_mask.copy()
                post_ent = pre_ent
                prompt_stab = 0.0
                pred_conf = 0.5
            else:
                cand_probs_lr = torch.sigmoid(cand_logits_lr)
                post_ent = float((binary_entropy_map(cand_probs_lr) * roi_w).sum() / roi_w.sum().clamp_min(1.0))
                cand_logits_hw = F.interpolate(cand_logits_lr, size=orig_hw, mode="bilinear", align_corners=False)
                cand_probs_hw = torch.sigmoid(cand_logits_hw)[0, 0].cpu().numpy()
                cand_mask = (cand_probs_hw > cfg.threshold).astype(np.uint8)
                fg = cand_mask > 0
                pred_conf = float(np.mean(np.maximum(cand_probs_hw[fg], 1.0 - cand_probs_hw[fg]))) if fg.any() else float(np.mean(1.0 - cand_probs_hw))

                if compute_risk_features and risk_boxes:
                    stabs = []
                    for rb in risk_boxes:
                        rbt = torch.tensor([rb], device=device, dtype=torch.float32)
                        rl = model.forward_from_embeddings(emb, rbt, output_size=orig_hw)
                        rm = (torch.sigmoid(rl)[0, 0].cpu().numpy() > cfg.threshold).astype(np.uint8)
                        stabs.append(dice_np(cand_mask, rm))
                    prompt_stab = float(np.mean(stabs))
                else:
                    prompt_stab = 1.0

        base_area = float(base_mask.sum())
        cand_area = float(cand_mask.sum())
        area_change = abs(cand_area - base_area) / max(base_area, 1.0)
        mask_disagree = 1.0 - dice_np(base_mask, cand_mask)
        shape_cons = shape_consistency_score(cand_mask)

        fg_ratio = cand_area / max(float(orig_hw[0] * orig_hw[1]), 1.0)
        if cand_area == 0 and base_area >= 16:
            catastrophic = True
        if fg_ratio > 0.85:
            catastrophic = True

        features = {
            "pre_entropy": pre_ent,
            "post_entropy": post_ent,
            "entropy_delta": post_ent - pre_ent,
            "prompt_stability": prompt_stab,
            "pred_confidence": pred_conf,
            "mask_disagreement": mask_disagree,
            "area_change": area_change,
            "param_drift": param_drift,
            "locator_conf": float(locator_conf),
            "shape_consistency": shape_cons,
            "grad_norm": last_grad_norm,
            "tta_loss": final_loss,
        }
    finally:
        model.adapter.load_state_dict(source_snap, strict=True)
        model.eval()
        for k, v in model.adapter.state_dict().items():
            if not torch.equal(v, source_snap[k]):
                raise RuntimeError(f"CRITICAL: Cardiac adapter rollback failed on tensor '{k}'!")
        rollback_verified = True

    return {
        "base_mask": base_mask,
        "cand_mask": cand_mask,
        "features": features,
        "catastrophic": catastrophic,
        "rollback_verified": rollback_verified,
        "latency_s": time.perf_counter() - t0,
    }
