"""Regression tests for Prostate B7/B8 linear z-score threshold fix (P1)."""

from __future__ import annotations

import math

import torch

from backend.engines.prostate.adaptation import restore_state, snapshot_state, verify_exact_restore
from backend.engines.prostate.arch import ResidualBottleneckAdapter
from backend.engines.prostate.safety import evaluate_b8_risk


def _base_cfg(**overrides):
    cfg = {
        "feature_names": ["adapter_l2_drift"],
        "means": [0.2942661840793906],
        "stds": [0.006155437152355061],
        "weights": [1.0],
        "intercept": 0.0,
        "risk_threshold": 1.2688323418248058,
        "catastrophe": {
            "min_baseline_fg_for_collapse_guard": 1e-4,
            "collapse_min_ratio_of_pre": 0.15,
            "max_expansion_mult_of_pre": 3.0,
            "max_fg_ratio": 0.85,
            "max_adapter_drift": 0.463856,
        },
    }
    cfg.update(overrides)
    return cfg


def _base_features(**overrides):
    f = {
        "is_finite": True,
        "losses_finite": True,
        "has_invalid_adapter_params": False,
        "pre_is_empty": False,
        "post_is_empty": False,
        "pre_fg_ratio": 0.04,
        "post_fg_ratio": 0.042,
        "drift": 0.295,
    }
    f.update(overrides)
    return f


def _old_buggy_b8(features, cfg):
    """Reference replica of the previous buggy sigmoid(z) > threshold comparison."""
    z = (features["drift"] - cfg["means"][0]) / cfg["stds"][0]
    prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))
    return "reject" if prob > cfg["risk_threshold"] else "accept"


def test_b8_risk_below_threshold_accepts() -> None:
    cfg = _base_cfg()
    feats = _base_features(drift=0.295)  # z ≈ +0.119 < 1.2688
    action, reasons = evaluate_b8_risk(feats, cfg)
    assert action == "accept"
    assert reasons == []
    assert math.isclose(feats["b8_risk_score"], (0.295 - cfg["means"][0]) / cfg["stds"][0], abs_tol=1e-5)
    assert 0.0 < feats["b8_risk_display_sigmoid"] < 1.0


def test_b8_risk_exact_equality_accepts() -> None:
    # Use exact IEEE-754 representable numbers so z == risk_threshold with zero round-trip error
    cfg = _base_cfg(means=[0.0], stds=[1.0], risk_threshold=1.25, catastrophe={**_base_cfg()["catastrophe"], "max_adapter_drift": 5.0})
    action_eq, reasons_eq = evaluate_b8_risk(_base_features(drift=1.25), cfg)
    assert action_eq == "accept", f"Exact equality should accept (strict '>'), got {action_eq} {reasons_eq}"
    action_gt, reasons_gt = evaluate_b8_risk(_base_features(drift=1.25 + 1e-9), cfg)
    assert action_gt == "reject" and "elevated_predicted_harm_risk" in reasons_gt


def test_b8_risk_above_threshold_rejects_and_proves_bug_fixed() -> None:
    cfg = _base_cfg()
    # Controlled case: drift = 0.305 -> z = +1.7438 > 1.2688 (but < B7 max_drift 0.4639)
    feats = _base_features(drift=0.305)
    old_decision = _old_buggy_b8(feats, cfg)
    assert old_decision == "accept", "Old buggy sigmoid(z) falsely accepted!"
    new_action, new_reasons = evaluate_b8_risk(feats, cfg)
    assert new_action == "reject"
    assert "elevated_predicted_harm_risk" in new_reasons
    assert feats["b8_risk_score"] > cfg["risk_threshold"]


def test_b8_very_large_positive_z_rejects() -> None:
    cfg = _base_cfg(catastrophe={**_base_cfg()["catastrophe"], "max_adapter_drift": 10.0})
    feats = _base_features(drift=5.0)  # z ≈ +764.5
    action, reasons = evaluate_b8_risk(feats, cfg)
    assert action == "reject"
    assert "elevated_predicted_harm_risk" in reasons
    assert feats["b8_risk_display_sigmoid"] == 1.0


def test_b8_very_large_negative_z_accepts() -> None:
    cfg = _base_cfg()
    feats = _base_features(drift=0.0)  # z ≈ -47.8
    action, reasons = evaluate_b8_risk(feats, cfg)
    assert action == "accept"
    assert reasons == []
    assert feats["b8_risk_score"] < -40.0
    assert 0.0 <= feats["b8_risk_display_sigmoid"] < 1e-6


def test_b7_catastrophe_guards_reject() -> None:
    cfg = _base_cfg()
    # 1. Empty collapse
    a, r = evaluate_b8_risk(_base_features(post_fg_ratio=0.0, post_is_empty=True), cfg)
    assert a == "reject" and "catastrophic_empty_collapse" in r
    # 2. Area collapse (< 15% of pre)
    a, r = evaluate_b8_risk(_base_features(pre_fg_ratio=0.10, post_fg_ratio=0.01), cfg)
    assert a == "reject" and "catastrophic_area_collapse" in r
    # 3. Foreground expansion (> 3x pre)
    a, r = evaluate_b8_risk(_base_features(pre_fg_ratio=0.02, post_fg_ratio=0.08), cfg)
    assert a == "reject" and "catastrophic_foreground_expansion" in r
    # 4. Catastrophic drift
    a, r = evaluate_b8_risk(_base_features(drift=0.90), cfg)
    assert a == "reject" and "catastrophic_adapter_drift" in r
    # 5. Invalid adapter params
    a, r = evaluate_b8_risk(_base_features(has_invalid_adapter_params=True), cfg)
    assert a == "reject" and "invalid_adapter_params" in r
    # 6. Legitimate empty-to-empty passes B7
    a, r = evaluate_b8_risk(_base_features(pre_fg_ratio=0.0, post_fg_ratio=0.0, pre_is_empty=True, post_is_empty=True), cfg)
    assert a == "accept" and r == []


def test_b8_missing_risk_feature_rejects() -> None:
    cfg = _base_cfg(feature_names=["nonexistent_feature"])
    a, r = evaluate_b8_risk(_base_features(), cfg)
    assert a == "reject"
    assert "missing_risk_feature:nonexistent_feature" in r


def test_b8_non_finite_feature_rejects() -> None:
    cfg = _base_cfg()
    for bad in (float("nan"), float("inf"), float("-inf")):
        a, r = evaluate_b8_risk(_base_features(drift=bad), cfg)
        assert a == "reject"
        assert "non_finite_feature:adapter_l2_drift" in r


def test_b8_invalid_calibration_parameters_reject() -> None:
    a, r = evaluate_b8_risk(_base_features(), {})
    assert a == "reject" and "invalid_calibration_config" in r

    bad_len = _base_cfg(means=[0.1, 0.2])
    a, r = evaluate_b8_risk(_base_features(), bad_len)
    assert a == "reject" and "invalid_calibration_config" in r

    bad_thr = _base_cfg(risk_threshold=float("nan"))
    a, r = evaluate_b8_risk(_base_features(), bad_thr)
    assert a == "reject" and "invalid_calibration_config" in r

    neg_std = _base_cfg(stds=[-0.1])
    a, r = evaluate_b8_risk(_base_features(), neg_std)
    assert a == "reject" and "invalid_calibration_config" in r


def test_rollback_restores_exact_state_after_rejection() -> None:
    adapter = ResidualBottleneckAdapter(256, 64, 8)
    snap = snapshot_state(adapter)
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(0.25)
    action, reasons = evaluate_b8_risk(_base_features(drift=0.310), _base_cfg())
    assert action == "reject" and "elevated_predicted_harm_risk" in reasons
    restore_state(adapter, snap)
    assert verify_exact_restore(adapter, snap)
