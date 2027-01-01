"""Prostate V1/V2 safety gates (B5, B6, B7, B8) — exact parity with frozen benchmark."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def evaluate_b5_b6_rule(features: Dict[str, float], th: Dict[str, float]) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    if not features["is_finite"]:
        reasons.append("non_finite_output")
    if features["post_fg_ratio"] < float(th.get("min_fg_ratio", 1e-4)):
        reasons.append("empty_or_undersegmented_mask")
    if features["post_fg_ratio"] >= 0.99 or features["post_fg_ratio"] > float(th.get("max_fg_ratio", 0.85)):
        reasons.append("all_foreground_collapse")
    if features["relative_fg_change"] > float(th.get("max_relative_fg_change", 0.60)):
        reasons.append("excessive_foreground_area_change")
    if features["pre_post_dice"] < float(th.get("min_pre_post_dice", 0.50)):
        reasons.append("low_pre_post_prediction_stability")
    if features["prompt_disagreement"] > float(th.get("max_prompt_consistency_l2", 0.15)):
        reasons.append("poor_prompt_consistency")
    if features["drift"] > float(th.get("max_adapter_drift", 5.0)):
        reasons.append("excessive_adapter_drift")
    if features["entropy"] > float(th.get("max_post_entropy", 0.65)):
        reasons.append("high_post_entropy")
    return ("reject", reasons) if reasons else ("accept", [])


def evaluate_b7_catastrophe(features: Dict[str, float], th: Dict[str, Any]) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    if not features["is_finite"] or not features["losses_finite"]:
        reasons.append("non_finite_loss_or_output")
    if features["pre_fg_ratio"] > 0 and features["post_fg_ratio"] == 0:
        reasons.append("catastrophic_empty_collapse")
    if features["post_fg_ratio"] > float(th.get("max_fg_ratio", 0.90)):
        reasons.append("catastrophic_all_foreground")
    if features["drift"] > float(th.get("max_adapter_drift", 10.0)):
        reasons.append("catastrophic_adapter_drift")
    return ("reject", reasons) if reasons else ("accept", [])


def evaluate_b8_risk(features: Dict[str, float], cfg: Dict[str, Any]) -> Tuple[str, List[str]]:
    cat_action, cat_reasons = evaluate_b7_catastrophe(features, cfg.get("catastrophe", {}))
    if cat_action == "reject":
        return "reject", cat_reasons
    feat_map = {
        "adapter_l2_drift": features["drift"],
        "entropy_delta": features["entropy_delta"],
        "relative_entropy_delta": features["relative_entropy_delta"],
        "post_entropy": features["entropy"],
        "post_prompt_consistency_l2": features["prompt_disagreement"],
        "consistency_delta": features["prompt_delta"],
        "relative_fg_change": features["relative_fg_change"],
        "prediction_disagreement": features["disagreement"],
        "pre_post_dice": features["pre_post_dice"],
        "locator_mean_prob": features["locator_conf"],
        "locator_max_prob": features["locator_conf"],
    }
    z = float(cfg.get("intercept", 0.0))
    for name, mean, std, w in zip(cfg["feature_names"], cfg["means"], cfg["stds"], cfg["weights"]):
        val = float(feat_map.get(name, features.get(name, 0.0)))
        if not math.isfinite(val):
            return "reject", [f"non_finite_feature:{name}"]
        s = float(std) if float(std) > 1e-12 else 1.0
        z += float(w) * (val - float(mean)) / s
    prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))
    features["b8_risk_score"] = round(prob, 6)
    if prob > float(cfg["risk_threshold"]):
        return "reject", [f"b8_risk_exceeded:{prob:.4f}>{float(cfg['risk_threshold']):.4f}"]
    return "accept", []
