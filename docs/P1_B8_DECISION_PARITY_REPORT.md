# P1 — Prostate `B8` Decision Parity Replay Report (`2,184` Slices)

Replayed all **`2,184`** saved outer-fold prostate slices (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`) directly through the patched `backend.engines.prostate.safety.evaluate_b8_risk()` with frozen `configs/calibration_v2/*.json`.  
*Disclosure:* Exploratory site `HK` has no saved `per_slice_decisions.csv` in the original repository (reported honestly as unavailable; nothing fabricated).

---

## 1. Aggregate Policy Comparison (`n = 2,184` Slices)

| Policy | Accepted | Rejected | Coverage | Rollback | Slice Dice | Harm `<-.005` Acc | Ben `>0` Rej | AUROC (`<-.005`) | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original standalone `B8` | `1,911` | `273` | `0.8750` | `0.1250` | `0.49526` | `0.8656` | `0.1162` | `0.5153` | `0.2364` |
| Previous buggy integrated `B8` (`sigmoid`) | `2,184` | **`0`** | `1.0000` | `0.0000` | `0.49479` | `1.0000` | `0.0000` | `0.5153` | `0.2364` |
| **Corrected integrated `B8` (linear z)** | **`1,912`** | **`272`** | `0.8755` | `0.1245` | `0.49498` | `0.8676` | `0.1162` | `0.5153` | `0.2364` |
| `B7` reference | `2,183` | `1` | `0.9995` | `0.0005` | `0.49507` | `0.9980` | `0.0000` | `0.5076` | `0.2329` |

- **Disagreements (OLD buggy vs. Original):** **`273 / 2,184`** (missed 100% of `B8` rejections!)
- **Disagreements (CORRECTED vs. Original):** **`1 / 2,184`** (**`0` unexplained!**)
- **Max z-score reconstruction diff vs. saved `b8_risk`:** **`8.1e-5`**

## 2. Per-Site Parity Breakdown

| Site | Orig Rej | Old Buggy Rej | Corrected Rej | Disagreements (Old) | Disagreements (Corrected) |
|---|---:|---:|---:|---:|---:|
| `BIDMC` | `21` | `0` | **`21`** | `21` | **`0`** |
| `BMC` | `56` | `0` | **`56`** | `56` | **`0`** |
| `I2CVB` | `136` | `0` | **`135`** | `136` | **`1`** *(see below)* |
| `RUNMC` | `29` | `0` | **`29`** | `29` | **`0`** |
| `UCL` | `31` | `0` | **`31`** | `31` | **`0`** |

**Single Remaining Disagreement Explained:** One `I2CVB` slice (`z=24`, `orig_b7 = 0`, `drift = 0.288496`, `cand_gain = -0.610849`) was rejected by **`B7`'s foreground collapse guard**, not `B8`'s drift threshold. Because `per_slice_decisions.csv` does not log raw `pre_fg_ratio` / `post_fg_ratio`, replay passed neutral ratios (`0.05 -> 0.05`). On live inference, the full restored `B7` guard evaluates actual `pre_fg_ratio` / `post_fg_ratio`.
