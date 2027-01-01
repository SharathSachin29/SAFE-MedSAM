# P12 — Candidate Classification & Integration Decision Matrix

| Candidate | Organ | Classification | Integrated as Default? | Evidence & Rationale |
|---|---|---|---|---|
| **P1 `B8` linear z-score + `B7` catastrophe fix** | Prostate | Verified implementation correction | **YES (retained from P1)** | `2,183/2,184` exact replay parity, `0` unexplained disagreements. |
| **Cardiac V1 `M5_TTA` + zero-param diagnostics** | Cardiac | Validated baseline | **YES (retained)** | Significant vs `M1` (`MYO +0.00129`, `p_holm < 1e-6`). |
| **`P8 L3` (largest connected component filter)** | Prostate | **Verified inference-only improvement** | **NO (opt-in `largest_cc=True`; default `L0` preserved)** | **`+6.72 pp` macro / `+7.71 pp` pt-wt (`0.6284 → 0.6956`)**, `-5.85 mm` HD95, zero retraining, zero extra slices. Kept opt-in pending external confirmation & P1–P7 parity preservation! |
| **`P8 L5` (volume longest-run gap≤2)** | Prostate | **Verified volume-context improvement** | **NO (requires 3D volume)** | **`+8.77 pp` pt-wt (`0.6284 → 0.7071`)**, **`-12.39 mm` HD95 (`33.17 → 20.78 mm`)**, worst site `I2CVB` `+17.60 pp`! |
| **`P8 L1/L2` (larger/adaptive padding)** | Prostate | Failed / harmful | **NO (rejected)** | `-5.44 pp` worse than `L0`; `pad=12` alone loses `-5.00 pp` vs `pad=4` on oracle boxes. |
| **`P9 S7_Ridge_PlusGuard` (expected-gain)** | Cardiac | **Promising research-only candidate** | **NO (awaiting external data)** | **`16/16`** zero-leakage LOVO wins in C2 stress tests (`ρ = +0.20` to `+0.34`). |
| **`P9 S3/S7_Ridge_PlusGuard`** | Prostate | Failed OOD | **NO** | `R² = -0.0943`, destroys `RUNMC` beneficial gain. |
| **`P3 B7 + EntDelta`** | Prostate | Exploratory research-only | **NO** | Modest gain (`+0.001846` vs `+0.001382`), drops below chance on `BMC` (`0.4899`). |
| **`M8` logistic gate** | Cardiac | Failed / underpowered online | **NO (disabled online)** | Skipped `30/36` cells; `ben_rej = 85.66%`. |
| **`param_drift` standalone** | Cardiac | Failed (confounded) | **NO** | Collapses to `AUROC@.010 = 0.20–0.30` stratified. |
