# P1 — Prostate `B8` Linear Z-Score Threshold Bug Fix Report

**Branch:** `fix/prostate-b8-linear-threshold` (branched from `main` @ `7fbde79b8c426d90c4cd9ab972dc54653b49285f`)  
**Scope:** Bug correction ONLY — **zero** retraining, **zero** recalibration, **zero** changes to original standalone repositories, trained checkpoints, calibration JSONs, or GitHub `main`.

---

## 1. Root Cause Confirmed
Original validated prostate benchmark (`SAFE-MedSAM/src/safety/gate_v2.py`) computes a **standardized linear z-score**:
```text
z = intercept + sum_i weight_i * ((x_i - mean_i) / max_safe(std_i))
reject iff (z > risk_threshold) OR (any B7 catastrophe guard triggers)
```
where all 6 site `calibration_v2_<SITE>.json` files store **`risk_threshold ∈ [1.1145, 1.3896]`** (all `> 1.0`).

The previous integrated backend (`backend/engines/prostate/safety.py`, inherited from `SAFE-MedSAM-Unified`) erroneously applied **`sigmoid(z)`** (`∈ (0, 1)`) before comparing against `risk_threshold > 1.0`. Consequently, the linear `B8` risk threshold could **never** fire in the integrated backend (`273 / 2,184` missed rejections).

## 2. Complete Parity Corrections Applied
1. **`evaluate_b8_risk()` (`backend/engines/prostate/safety.py`):**
   - Compares raw **linear z-score** `z` directly against `risk_threshold` using strict `>` (equality `z == risk_threshold` accepts, matching `gate_v2.py`).
   - Exposes `b8_risk_display_sigmoid` separately as an **uncalibrated display value only** — never compared against `risk_threshold`.
   - Rejects explicitly on missing risk features (`missing_risk_feature:<name>`), non-finite features (`non_finite_feature:<name>`), or invalid calibration configs (`invalid_calibration_config`).
   - Evaluates **both** `B7` and `B8` and collects all reasons (matches `RiskAwareSafetyGateV2.evaluate()`).
2. **`evaluate_b7_catastrophe()` (`backend/engines/prostate/safety.py`):**
   - Restored missing checks from `CatastropheGuardGate.check_indicators()`: `invalid_adapter_params`, `catastrophic_area_collapse` (`< 15%` of pre), `catastrophic_foreground_expansion` (`> 3×` pre), `post_fg >= 0.99`, and `not isfinite(drift)`.
3. **`backend/engines/prostate/inference.py`:**
   - Populates `has_invalid_adapter_params`, `pre_is_empty`, and `post_is_empty`.
   - Clarifies warning message that `b8_risk_score` is a linear z-score and `b8_risk_display_sigmoid` is uncalibrated display-only.

## 3. Crucial Distinction (No Overclaiming!)
- **Implementation correctness:** **FIXED** (`0` unexplained disagreements across `2,184` slices; live GPU rejection & exact `B1` fallback verified).
- **Harm-detection discrimination (`AUROC`):** **UNCHANGED (`0.5153`, `AUPRC = 0.2364`).** Removing an erroneous monotonic `sigmoid` before thresholding restores exact decision parity; it does **not** improve the underlying single-feature `adapter_l2_drift` ranking.
- **Segmentation performance & safety policy effectiveness:** Matches the original frozen V1/V2 benchmark (`B8` remains weak across sites; `B7` remains intact and operational; default gate unchanged).
