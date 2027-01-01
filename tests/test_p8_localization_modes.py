"""Regression tests for P8 opt-in prostate localization helper (largest_cc=False preserves exact L0 parity)."""

from __future__ import annotations

import numpy as np

from backend.engines.prostate.preprocessing import extract_prostate_box


def test_extract_prostate_box_l0_default_keeps_union():
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[40:60, 40:60] = 0.9   # Main gland blob (400 px)
    prob[5:12, 100:108] = 0.8  # Spurious distant noise island (56 px)
    b_l0 = extract_prostate_box(prob, (256, 256), threshold=0.35, min_area=20, pad=12)
    assert b_l0 is not None
    # L0 union stretches to x2 >= 216, y1 <= 10
    assert b_l0[1] <= 10 and b_l0[2] >= 216


def test_extract_prostate_box_l3_largest_cc_drops_noise_island():
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[40:60, 40:60] = 0.9   # Main gland blob (400 px)
    prob[5:12, 100:108] = 0.8  # Spurious distant noise island (56 px)
    b_l3 = extract_prostate_box(prob, (256, 256), threshold=0.35, min_area=20, pad=12, largest_cc=True)
    assert b_l3 is not None
    # L3 largest CC tightly frames main blob [80..120] +/- 12 -> [68, 68, 132, 132]
    assert b_l3 == (68, 68, 132, 132)


def test_extract_prostate_box_below_min_area_returns_none():
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[10:12, 10:12] = 0.9  # 4 px < min_area=20
    assert extract_prostate_box(prob, (256, 256), largest_cc=True) is None
