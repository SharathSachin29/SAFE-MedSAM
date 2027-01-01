"""Cardiac M&Ms V1 online safety diagnostics.

Note: The learned 11-feature logistic gate (M8) is intentionally NOT enabled in
validated online inference because it skipped 30/36 cells under cross-vendor shift
in the 3-seed benchmark. Zero-parameter signals (prompt_stability, area_change,
mask_disagreement, post_entropy, param_drift) are reported transparently alongside
hard catastrophic guards.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple


def summarize_cardiac_safety(catastrophic: bool, features: Dict[str, Any]) -> Tuple[str, list[str]]:
    reasons: list[str] = []
    if catastrophic:
        reasons.append("catastrophic_guard_triggered")
        return "reject_catastrophic", reasons
    return "candidate_reported_no_m8_gate", [
        "m8_logistic_gate_omitted_per_v1_validation",
        "inspect_zero_param_risk_signals_directly",
    ]
