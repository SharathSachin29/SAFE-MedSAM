# P5 — Statistical Validation Report

## 1. Methodological Standards
- **Strict aggregation separation:** Cardiac 3-seed metrics (`N = 316` independent patients, vendor-macro average across 4 vendors × 3 seeds × ED/ES) and Prostate outer LOSO metrics (`n = 104` patients across 5 sites; `HK` exploratory separately) are NEVER mixed with slice-level metrics (`n = 2,184` slices) or single-case external tests (`n = 1`).
- **Multiple-comparison control:** Cardiac pairwise tests vs `M1` use patient-averaged paired Wilcoxon signed-rank tests with **Holm–Bonferroni** adjustment (`FINAL_3SEED_RESULTS_REPORT.md`).
- **Clustering:** Confidence intervals for `P2-A..F` use patient-clustered bootstrap (`500` draws) across `N = 316` unique patients.

## 2. Cardiac M&Ms Verified Paired Comparisons vs `M1` (`N = 316`, 3-Seed Holm–Bonferroni)
| Structure | Method | `ΔDice` (95% CI) | Cohen's `d_z` | `p_holm` | Significant? |
|---|---|---|---:|---:|---|
| `LV` | `M0` (Zero-Shot) | `-0.01153` `[-0.01362, -0.00960]` | `-0.640` | `<1e-6` | Yes (worse) |
| `LV` | `M5` (TTA) | `+0.00031` `[+0.00017, +0.00046]` | `+0.243` | `0.00099` | Yes (better) |
| `LV` | `M8` (Logistic) | `+0.00008` `[+0.00003, +0.00013]` | `+0.181` | `0.00454` | Yes (smaller gain) |
| `LV` | `M12` (`nnUNetv2 50ep`) | `+0.01693` `[+0.01006, +0.02357]` | `+0.275` | `<1e-6` | Yes (better) |
| `MYO` | `M0` (Zero-Shot) | `-0.30049` `[-0.31116, -0.28983]` | `-3.160` | `<1e-6` | Yes (collapsed) |
| `MYO` | `M5` (TTA) | `+0.00129` `[+0.00095, +0.00165]` | `+0.411` | `<1e-6` | Yes (better) |
| `MYO` | `M13_dec` (`4.06M`) | `-0.00198` `[-0.00365, -0.00035]` | `-0.134` | `0.05526` | No |
| `MYO` | `M12` (`nnUNetv2 50ep`) | `+0.01846` `[+0.01112, +0.02562]` | `+0.284` | `<1e-6` | Yes (better) |
| `RV` | `M5` (TTA) | `+0.00033` `[+0.00018, +0.00051]` | `+0.215` | `0.00638` | Yes (better) |
| `RV` | `M8` (Logistic) | `+0.00003` `[-0.00001, +0.00009]` | `+0.071` | `1.00000` | No |

## 3. Prostate Outer LOSO Paired Comparisons (`n = 104` Patients, 5 Sites)
| Comparison | Mean `ΔDice` | 95% Bootstrap CI | Cohen's `d_z` | Wilcoxon `p` | Improved / Harmed / Tied |
|---|---:|---|---:|---:|---|
| `B8 - B1` | `+0.00715` | `[+0.00500, +0.00939]` | `+0.616` | `< 1e-4` | `79 / 25 / 0` |
| `B8 - B4` | `+0.00001` | `[-0.00050, +0.00049]` | `+0.005` | `0.4400` | `43 / 37 / 24` |
| `B8 - B7` | `-0.00004` | `[-0.00055, +0.00043]` | `-0.015` | `0.5478` | `42 / 37 / 25` |
| `B8 - B0` | `+0.00826` | `[+0.00207, +0.01495]` | `+0.247` | `0.0613` | `57 / 47 / 0` |
| `B8 - B5` | `+0.00771` | `[+0.00585, +0.00967]` | `+0.770` | `< 1e-4` | `82 / 20 / 2` |
| `B4 - B1` | `+0.00714` | `[+0.00487, +0.00951]` | `+0.587` | `< 1e-4` | `76 / 28 / 0` |
| `B8 - B3` | `-0.00283` | `[-0.00627, +0.00070]` | `-0.156` | `0.0545` | `43 / 61 / 0` |

*(Matched 3-seed prostate desktop-box run `n=116`: `B4 - B1 = -0.0029`, `95% CI [-0.0061, +0.0003]`, Wilcoxon Holm `p = 0.4705`, n.s. — confirming site & prompt sensitivity!)*

## 4. Figure Index (`docs/figures/`, 300 DPI PNG + Vector PDF + SVG)
All 15 figures generated strictly from verified logs (`fig01`–`fig15`), zero fabricated data.
