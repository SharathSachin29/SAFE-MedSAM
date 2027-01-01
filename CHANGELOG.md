# Changelog — SAFE-MedSAM

## `v3.0.0-research` (`research/safe-medsam-v3`)
### Added
- **P8 Prostate Automatic Localization Audit (6 Sites, `n=116` pts, Zero Retraining):**
  - Discovered that noisy distant blobs inflate `L0` union boxes: single-slice **`L3` (largest CC)** jumps 6-site macro 3D Dice **`0.6284 → 0.6956` (`+6.72 pp` macro / `+7.71 pp` pt-wt, 95% CI `[+5.93, +9.50] pp`)**, HD95 `33.17 → 27.32 mm`!
  - Volume-context **`L5` (`L3` + longest-run gap≤2 interpolation)** reaches **`0.7071` (`+8.77 pp` pt-wt)**, slashing HD95 **`33.17 → 20.78 mm` (`-12.39 mm`)** and lifting worst site `I2CVB` **`0.4398 → 0.6158` (`+17.60 pp`)**.
  - Quantified `pad=12` vs `pad=4` oracle penalty (**`-5.00 pp`**: `0.9391 → 0.8891` with frozen `B1`).
  - Added strictly opt-in `largest_cc=False` parameter in `backend/engines/prostate/preprocessing.py` (default `L0` preserved for P1–P7 parity) + 3 unit tests (`tests/test_p8_localization_modes.py`).
- **P9 Benefit-Aware Safety Research (Strictly Source-Only):**
  - Continuous `ΔDice` expected-gain regression (`Ridge`/`Huber`) flipped cardiac C1 `excess_vs_m9` from `-0.00027 → +0.000138` and beat `Always_Accept` in **`16/16`** cardiac C2 stress-test vendor-regime cells (`Huber ρ = +0.3440`, `p = 4.52e-8` at `5, 5e-4`).
  - Documented honest prostate OOD failure (`R² = -0.0943`) and clarified cross-organ `entropy_delta` Spearman correlation sign (both negative!).
- **P10 External Validation Audit & P11 MD4 Compliance Matrix:**
  - Verified against original `md4.pdf` rubric weights (`68.5/100` strict provisional; `7.81/10` excluding unwritten paper/submission bonus) and Crossref-verified literature log (`32` journal + `20` comparators).
- **7 New Publication-Quality Figures (`docs/figures/fig16`–`fig22`, PNG 300 DPI + PDF + SVG)** — **22 total figures (`66` files)**.
- **Consolidated Summary & Candidate Matrix:** `docs/P12_CONSOLIDATED_RESEARCH_SUMMARY.md`, `docs/P12_CANDIDATE_CLASSIFICATION.md`, `docs/P12_PROPOSED_RETRAINING_PLAN.md`.

## `v2.0.0-backend` (`main` @ `3f1567e`)
- P1 prostate `B8` linear z-score fix (`db034a8`), P2/P3 safety audits, P4 20-switch GPU validation, P5 `fig01`–`fig15`, P6 `unshare -rn` offline test & fixed Windows launcher, P7 PR #1/#2 merged & clean-clone verified.

## `v1.0.0-backend` (`main` @ `7fbde79`)
- Initial dual-organ FastAPI backend integrating `SAFE-MedSAM-MnMs` V1 (`LV/MYO/RV`) and `SAFE-MedSAM` V1/V2 (`whole_gland`).
