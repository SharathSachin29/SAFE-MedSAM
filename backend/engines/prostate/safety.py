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


def evaluate_b7_catastrophe(features: Dict[str, Any], th: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Exact parity with SAFE-MedSAM/src/safety/gate_v2.py CatastropheGuardGate.check_indicators."""
    reasons: List[str] = []
    if not features.get("is_finite", False):
        reasons.append("non_finite_output")
    if not features.get("losses_finite", True):
        reasons.append("non_finite_loss")
    if bool(features.get("has_invalid_adapter_params", False)):
        reasons.append("invalid_adapter_params")

    pre_fg = float(features["pre_fg_ratio"])
    post_fg = float(features["post_fg_ratio"])
    pre_is_empty = bool(features.get("pre_is_empty", pre_fg == 0.0))
    post_is_empty = bool(features.get("post_is_empty", post_fg == 0.0))
    min_base_fg = float(th.get("min_baseline_fg_for_collapse_guard", 1e-4))
    collapse_min_ratio = float(th.get("collapse_min_ratio_of_pre", 0.15))
    max_expansion_mult = float(th.get("max_expansion_mult_of_pre", 3.0))
    max_fg_ratio = float(th.get("max_fg_ratio", 0.85))
    max_drift = float(th.get("max_adapter_drift", 0.50))

    if (not pre_is_empty) and post_is_empty:
        reasons.append("catastrophic_empty_collapse")
    elif pre_fg >= min_base_fg and post_fg < collapse_min_ratio * pre_fg:
        reasons.append("catastrophic_area_collapse")

    if post_fg >= 0.99 or post_fg > max_fg_ratio:
        reasons.append("all_foreground_collapse")
    elif pre_fg >= min_base_fg and post_fg > max_expansion_mult * pre_fg:
        reasons.append("catastrophic_foreground_expansion")

    drift = float(features.get("drift", float("nan")))
    if not math.isfinite(drift) or drift > max_drift:
        reasons.append("catastrophic_adapter_drift")

    return ("reject", reasons) if reasons else ("accept", [])


def evaluate_b8_risk(features: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Exact parity with SAFE-MedSAM/src/safety/gate_v2.py RiskAwareSafetyGateV2.evaluate.

    Compares the standardized LINEAR z-score directly against `cfg['risk_threshold']`
    (strict `>`; equality is accepted). Never applies sigmoid before thresholding.
    An optional uncalibrated display-only sigmoid value is exposed separately under
    `b8_risk_display_sigmoid` and is never used for gating decisions.
    """
    if not isinstance(cfg, dict):
        return "reject", ["invalid_calibration_config"]

    _, cat_reasons = evaluate_b7_catastrophe(features, cfg.get("catastrophe", {}))
    reasons: List[str] = list(cat_reasons)

    required_keys = ("feature_names", "means", "stds", "weights", "risk_threshold")
    if any(k not in cfg for k in required_keys):
        reasons.append("invalid_calibration_config")
        return "reject", reasons

    feature_names = cfg["feature_names"]
    means = cfg["means"]
    stds = cfg["stds"]
    weights = cfg["weights"]
    try:
        intercept = float(cfg.get("intercept", 0.0))
        risk_threshold = float(cfg["risk_threshold"])
    except (TypeError, ValueError):
        reasons.append("invalid_calibration_config")
        return "reject", reasons

    if (
        not isinstance(feature_names, (list, tuple))
        or not (len(feature_names) == len(means) == len(stds) == len(weights))
        or not math.isfinite(intercept)
        or not math.isfinite(risk_threshold)
    ):
        reasons.append("invalid_calibration_config")
        return "reject", reasons

    # Map integrated engine keys to canonical SafetyIndicatorsV2 feature names
    feat_map: Dict[str, Any] = {
        "adapter_l2_drift": features.get("drift"),
        "entropy_delta": features.get("entropy_delta"),
        "relative_entropy_delta": features.get("relative_entropy_delta"),
        "pre_entropy": features.get("entropy_pre"),
        "post_entropy": features.get("entropy"),
        "pre_prompt_consistency_l2": features.get("prompt_disagreement_pre"),
        "post_prompt_consistency_l2": features.get("prompt_disagreement"),
        "consistency_delta": features.get("prompt_delta"),
        "relative_fg_change": features.get("relative_fg_change"),
        "prediction_disagreement": features.get("disagreement"),
        "pre_post_dice": features.get("pre_post_dice"),
        "locator_mean_prob": features.get("locator_conf"),
        "locator_max_prob": features.get("locator_max_prob", features.get("locator_conf")),
    }

    if not feature_names:
        z = 0.0
    else:
        z = intercept
        for name, mean, std, w in zip(feature_names, means, stds, weights):
            try:
                mu = float(mean)
                sd = float(std)
                wt = float(w)
            except (TypeError, ValueError):
                reasons.append("invalid_calibration_config")
                return "reject", reasons
            if not (math.isfinite(mu) and math.isfinite(sd) and math.isfinite(wt)) or sd < 0.0:
                reasons.append("invalid_calibration_config")
                return "reject", reasons

            raw_val = feat_map[name] if (name in feat_map and feat_map[name] is not None) else features.get(name)
            if raw_val is None:
                reasons.append(f"missing_risk_feature:{name}")
                z = float("inf")
                break
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                reasons.append(f"non_finite_feature:{name}")
                z = float("inf")
                break
            if not math.isfinite(val):
                reasons.append(f"non_finite_feature:{name}")
                z = float("inf")
                break

            denom = sd if sd > 1e-12 else 1.0
            z += wt * ((val - mu) / denom)

    if math.isfinite(z):
        features["b8_risk_score"] = round(z, 6)
        # Uncalibrated display transform ONLY — NEVER compared against risk_threshold!
        features["b8_risk_display_sigmoid"] = round(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z)))), 6)
        features["b8_risk_threshold"] = round(risk_threshold, 6)
        if feature_names and z > risk_threshold:
            reasons.append("elevated_predicted_harm_risk")
    else:
        features["b8_risk_threshold"] = round(risk_threshold, 6)
        if not any(r.startswith(("missing_risk_feature:", "non_finite_feature:")) for r in reasons):
            reasons.append("non_finite_risk_score")

    return ("reject", reasons) if reasons else ("accept", [])
