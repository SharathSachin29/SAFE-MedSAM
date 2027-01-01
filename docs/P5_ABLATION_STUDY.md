# P5 — Ablation Study

## 1. Cardiac M&Ms Ablation (`N = 316`, 3-Seed Vendor-Macro)
| Step | Component Added | `LV` Dice | `MYO` Dice | `RV` Dice | Takeaway |
|---|---|---:|---:|---:|---|
| `M0` | Frozen MedSAM zero-shot (auto box) | `0.8682` | `0.4857` | `0.8487` | Zero-shot collapses on annular myocardium. |
| `M1` | + `70,208`-param `ResidualBottleneckAdapter` | `0.8797` | **`0.7974`** | `0.8543` | **Adapter provides `>99%` of total gain** (`+0.3117` MYO!). |
| `M2` | + TENT entropy minimization | `0.8799` | `0.7985` | `0.8547` | Small positive increment (`+0.0011` MYO). |
| `M3` | + Prompt consistency | `0.8800` | `0.7983` | `0.8544` | Small positive increment. |
| `M5` | Combined TTA (default) | **`0.8800`** | **`0.7986`** | **`0.8547`** | Best `70K` adapter-TTA method; statistically significant vs `M1`. |
| `M8` | + Learned logistic gate | `0.8798` | `0.7977` | `0.8544` | Over-rejects (`86%` rejected, `30/36` cells skipped). |
| `M13_dec` | `4.06M` mask decoder fine-tuning | `0.8802` | `0.7940` | `0.8531` | `58×` more trainable params, slightly worse `MYO`/`RV` than `M5`. |

## 2. Prostate Outer LOSO Ablation (`n = 104`, 5 Outer Sites)
| Step | Component Added | 5-Site Macro | 104-Pt Weighted | `HD95` (mm) | Takeaway |
|---|---|---:|---:|---:|---|
| `B0` | Frozen MedSAM zero-shot | `0.5969` | `0.6180` | `33.96` | Strong zero-shot baseline limited by coarse boxes. |
| `B1` | + `70,208`-param adapter | `0.6062` | `0.6191` | `34.02` | Improves macro Dice (`+0.0093`). |
| `B2` | + TENT entropy minimization | `0.6103` | `0.6246` | `33.49` | `+0.0056` pt-wt gain vs `B1`. |
| `B3` | + Prompt consistency | **`0.6118`** | **`0.6290`** | **`32.95`** | Best overall single TTA objective on V1/V2 outer folds. |
| `B4` | Combined TTA | `0.6117` | `0.6262` | `33.37` | `+0.0071` pt-wt gain vs `B1`, lower `NT`. |
| `B5` | + V1 risk gate | `0.6049` | `0.6185` | `33.95` | Over-rejects (`47.4%` rollback), harms Dice. |
| `B6` | + Raw drift gate | `0.6049` | `0.6187` | `33.94` | Over-rejects (`50.9%` rollback), harms Dice. |
| `B7` | + Catastrophe guard only | **`0.6118`** | **`0.6263`** | `33.37` | Prevents collapses with `0.03%` rollback. |
| `B8` | + Linear z-drift gate (P1 fixed) | `0.6117` | `0.6262` | `33.39` | Identical net Dice to `B4`/`B7` (`p=0.44` / `0.55`). |

*Upper-bound diagnostic:* Oracle GT-box MedSAM reaches `0.9209` (`6`-site macro, `3.02 mm` HD95), proving localization quality dominates over TTA/adapter tuning.
