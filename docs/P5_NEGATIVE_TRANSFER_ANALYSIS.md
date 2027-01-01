# P5 — Negative Transfer Analysis

## 1. Cardiac M&Ms Negative Transfer
- **Conservative regime (`steps=1`, `lr=1e-4`, `n=5,688` obs):**
  - `M5` always-accept: `NTR(Δ<0) = 43.42%`, `mNTR(Δ<-0.005) = 3.11%`, `mNTR(Δ<-0.010) = 0.62%` (mean `Δ = +0.000647`).
  - `M8` logistic: `NTR = 5.92%`, `mNTR@.005 = 1.05%`, **at the cost of rejecting `85.66%` of beneficial updates** (`mean Δ = +0.000162`).
  - `P2-A..F` at `q=0.80`: reduce `mNTR@.005` (`0.91–1.30%`), **yet discard too many large beneficial updates** and lose to random `M9` (`excess_vs_m9 = -0.000266` to `-0.000332`).
- **Stress-test regime (`960` 3D obs, `seed=42`):**
  - `(3, 3e-4)`: `harm005 = 21.7%`, `harm010 = 7.9%`, `Δ = +0.000855`
  - `(3, 5e-4)`: `harm005 = 35.4%`, `harm010 = 17.9%`, `Δ = -0.001961` (**net negative transfer!**)
  - `(5, 3e-4)`: `harm005 = 25.4%`, `harm010 = 10.8%`, `Δ = +0.000272`
  - `(5, 5e-4)`: `harm005 = 39.2%`, `harm010 = 21.3%`, `Δ = -0.003172` (**severe net negative transfer!**)

## 2. Prostate Outer LOSO Negative Transfer (`n = 104` Patients / `2,184` Slices)
- **`B4` (always accept):** `26.92%` patients `< 0`, `13.46%` `< -0.005`; slice-level `NTR<0 = 30.54%`, `harm<-.005 = 23.17%`.
- **`B7` (catastrophe guard):** Catches `I2CVB_Case14 z=24` (`-0.6108` collapse) with `0.03%` rollback (`0.00%` beneficial rejection).
- **`B8` (corrected linear z):** `24.04%` patients `< 0`, `10.58%` `< -0.005`, slice-level `harm005_acc = 86.76%`, `ben0_rej = 11.62%`.
- **Site heterogeneity:** `BIDMC` (`-0.00799` slice gain) and `I2CVB` (`-0.00317`) experience net negative slice transfer under `B4`, whereas `RUNMC` (`+0.01248`) improves substantially.
