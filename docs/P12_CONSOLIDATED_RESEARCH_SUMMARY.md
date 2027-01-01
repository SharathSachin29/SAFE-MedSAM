# P8–P12 Consolidated Research Summary

## 1. P8 — Prostate Automatic Localization Breakthrough (Zero Retraining, `n=116` pts, 6 Sites)
Protocol SHA-256: `860CE5F5BF2FA8F1BABB3CC2343684457F3A33D3B3BB3B9BB53ADA384143F9C8` (`2,098.7 s`, peak `2,973.3 MiB`, `2,587` cache hits).

| Method | 6-Site Macro Dice | 5-Outer Macro Dice | 116-Pt Wt Dice | Δ vs `L0` (95% CI) | HD95 (mm) | Recall | Prec | Context |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **`L0` (baseline)** | `0.6284` | `0.6021` | `0.6280` | `0.0000` | `33.17` | `0.871` | `0.694` | Single-slice |
| `L1` (`pad=20`) | `0.5819` | `0.5608` | `0.5736` | **`-0.0544`** `[-0.0635, -0.0459]` | `36.11` | `0.871` | `0.694` | Single-slice |
| `L2` (adaptive pad) | `0.5821` | `0.5569` | `0.5733` | **`-0.0547`** `[-0.0625, -0.0471]` | `36.83` | `0.871` | `0.694` | Single-slice |
| **`L3` (largest CC)** | **`0.6956`** | **`0.6737`** | **`0.7051`** | **`+0.0771`** `[+0.0593, +0.0950]` | **`27.32`** | `0.870` | `0.696` | **Single-slice** |
| `L4` (`L3` + smooth) | `0.6997` | `0.6789` | `0.7085` | `+0.0805` `[+0.0632, +0.0989]` | `26.30` | `0.870` | `0.696` | Volume |
| **`L5` (`L3` + gap≤2)** | **`0.7071`** | **`0.6863`** | **`0.7156`** | **`+0.0877`** `[+0.0677, +0.1072]` | **`20.78`** | **`0.889`** | **`0.735`** | **Volume** |
| `L7` (multi-scale) | `0.6409` | `0.6153` | `0.6412` | `+0.0133` `[+0.0065, +0.0203]` | `30.59` | `0.875` | `0.698` | Single-slice |
| `Oracle_pad4_B0` | `0.9208` | `0.9222` | `0.9224` | `+0.2944` | `2.73` | `1.000` | `1.000` | Eval-only |
| `Oracle_pad4_B1` | `0.9391` | `0.9407` | `0.9396` | `+0.3116` | `2.07` | `1.000` | `1.000` | Eval-only |
| `Oracle_pad12_B1` | `0.8891` | `0.8907` | `0.8887` | `+0.2607` | `3.74` | `1.000` | `1.000` | Eval-only (`-5.00 pp` pad cost!) |

- **Worst site `I2CVB`:** `L0 = 0.4398` → `L3 = 0.5806` (**`+14.09 pp`**) → `L5 = 0.6158` (**`+17.60 pp`**, HD95 `41.70 → 27.52 mm`).
- **Default preserved:** `L0` remains default in `extract_prostate_box(..., largest_cc=False)` to keep exact P1–P7 parity; **`largest_cc=True` (`L3`)** is exposed as an opt-in parameter verified by unit tests (`tests/test_p8_localization_modes.py`).

## 2. P9 — Benefit-Aware Expected-Gain Safety Research (Strictly Source-Only)
Protocol SHA-256: `D9B463D4DE811894431F3801FB1BB3A6FDC533FE1C59E3E2759AA17FAE9D0670`.
- **Cardiac C1 (`5,688` conservative obs, LOVO):** `S3_Ridge` (`+0.000608`, `excess_vs_m9 = +0.000138`) and `S4_Huber` (`+0.000635`, `excess_vs_m9 = +0.000128`) flipped excess-vs-random from **negative (`-0.00027` for `S1/S2`) to positive**, while remaining just under `Always_Accept` (`+0.000647`).
- **Cardiac C2 (`960` stress-test obs, LOVO per `(steps, lr)`):** **`S3`/`S7` beat `Always_Accept` in `16/16` (`4/4` vendors × `4/4` regimes!)** — at `(5, 5e-4)`, `Huber ρ = +0.3440` (`p = 4.52e-8`), lifting Vendor `B` from `-0.007171 → -0.000731`!
- **Prostate (`2,184` slices, 5 outer LOSO):** Linear expected-gain Ridge **failed OOD** (`R² = -0.0943`, `ρ = -0.0006`), improving `4/5` sites but discarding `RUNMC`'s large gains (`+0.01248 → +0.00303`).
- **Entropy sign clarified:** BOTH organs show **negative Spearman `ρ`** between `entropy_delta (post - pre)` and continuous `ΔDice` (`-0.1850` cardiac C1, `-0.2170` prostate); only the binary `Δ < -0.005` tail AUROC flipped direction on cardiac.

## 3. P10 — External Validation & P11 — MD4 Academic Compliance
- **External validation:** **`BLOCKED` (cardiac)** — no `M&Ms-2`/`ACDC`/`Sunnybrook` locally; **`PARTIAL` (prostate)** — `n=1` historical `Prostate158 test/001` pilot (`B1=0.6735`, `B8=0.6679`, `nnU-Net 2D=0.5999`). Full `Prostate158` (`CC-BY 4.0`, `~1–2 GB`) is the highest-priority next experiment.
- **Strict provisional rubric (`md4.pdf`, official weights):** **`68.5 / 100` (`6.85 / 10`)** overall (`62.5 / 80` = **`7.81 / 10`** excluding the not-yet-written Week 14 LaTeX paper & submission bonus).
- **Literature verification:** `32` Crossref-verified peer-reviewed journal articles (`26` from 2023–2026) + `20` inline conference/preprint comparators.
