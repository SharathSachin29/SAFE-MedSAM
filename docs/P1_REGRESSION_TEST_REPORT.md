# P1 — Regression & Real-GPU Test Report

## 1. Automated Unit & Regression Suites (`19 / 19 PASSED`)
Executed cleanly without modifying `medsam_env`:
- **`tests/test_prostate_b8_regression.py` (`10 / 10 PASSED`):**
  1. `test_b8_risk_below_threshold_accepts` — PASS
  2. `test_b8_risk_exact_equality_accepts` (`z == 1.25` accepts, `1.25 + 1e-9` rejects) — PASS
  3. `test_b8_risk_above_threshold_rejects_and_proves_bug_fixed` (old sigmoid accepts, fixed linear z rejects) — PASS
  4. `test_b8_very_large_positive_z_rejects` — PASS
  5. `test_b8_very_large_negative_z_accepts` — PASS
  6. `test_b7_catastrophe_guards_reject` (empty collapse, `<15%` area collapse, `>3×` expansion, drift, invalid params, empty→empty pass) — PASS
  7. `test_b8_missing_risk_feature_rejects` — PASS
  8. `test_b8_non_finite_feature_rejects` (`nan`, `+inf`, `-inf`) — PASS
  9. `test_b8_invalid_calibration_parameters_reject` — PASS
  10. `test_rollback_restores_exact_state_after_rejection` — PASS
- **`tests/test_unit_api_and_guards.py` (`9 / 9 PASSED`):** All API, guard, upload, path-traversal, corrupt-checkpoint, lock, and rollback tests remain green.

## 2. Live RTX 3050 6 GB Real-GPU Validation
- **Anonymized `BIDMC` accepted slice (`z=24`, `B8`):** `b8_z = -0.113728 <= 1.268832` (`display_sigmoid = 0.471599`) → **`accept`**, `fg_base = 5,259 → fg_final = 5,057`, `rollback_verified = True`.
- **Anonymized `BIDMC` rejected slice (`z=18`, `B8`):** `b8_z = +1.730655 > 1.268832` (`display_sigmoid = 0.849496`, which old buggy code would have falsely accepted!) → **`reject`** (`["elevated_predicted_harm_risk"]`), `fg_base = 5,156 → fg_final = 5,156`, **`exact_b1_mask_match = True`**, `rollback_verified = True`.
- **Note on live FP32 vs cached FP16 drift:** One borderline slice (`saved b8_risk = 1.4707`, `drift = 0.3033`) measured `drift = 0.2981` (`z = 0.6234`) under live FP32 encoding, illustrating sensitivity of `adapter_l2_drift` near the narrow `CV = 2.51%` threshold.
- **Alternating Cardiac ↔ Prostate Check (4 rounds):** Cardiac `LV=858, MYO=686, RV=866` unchanged (flat `361.07 MiB`); prostate `z=18` rejected / `z=24` accepted (flat `359.73 MiB`); peak VRAM **`2,761.73 MiB`**; `4/4` rollback verified.
- **Original Checkpoint Integrity:** **`85 / 85`** original protected files verified (`0` mismatches).
