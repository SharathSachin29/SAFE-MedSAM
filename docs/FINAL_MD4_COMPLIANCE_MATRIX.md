# Final MD4 Assignment Compliance Matrix

**Project:** SAFE-MedSAM (*Segment Anything for Medicine Across Hospitals: Label-Free Test-Time Adaptation of MedSAM to New Scanners*)  
**Release:** `v1.0.0-backend` (frozen backend milestone)  
**Primary MD4 Datasets:** M&Ms Cardiac MRI (`N = 316`, 4-vendor Leave-One-Vendor-Out) and Public Multi-Site Prostate T2w MRI (SAML 6-site Leave-One-Site-Out, `N = 116`).  
**Evaluation Standard:** Strict academic audit — code existence alone does not establish compliance; negative results and protocol caveats are disclosed transparently.

---

## 1. Completed Mandatory Requirements

| Requirement | Cardiac MRI (`M&Ms`, 4-Vendor LOVO) | Prostate MRI (SAML, 6-Site LOSO) | Verified Evidence |
|---|---|---|---|
| **MedSAM zero-shot baseline** | `M0` (`3/3` seeds, `N=316`: `LV=0.8682, MYO=0.4857, RV=0.8487`) | `B0` (`5` outer LOSO `0.5969` macro / `0.6180` pt-wt) | Frozen standalone benchmark reports + `docs/P5_FINAL_METRICS.csv` |
| **MedSAM adapter / fine-tuning** | `M1` (`70,208` params: `LV=0.8797, MYO=0.7974, RV=0.8543`) + `M13_dec` (`4.06M`) | `B1` (`70,208` params: `0.6062` macro) + `DecoderFT` (`~4.06M`, `0.6909` 6-site macro, `seed=42`) | Frozen checkpoints verified (`86/86` SHA-256) |
| **TENT-style entropy minimization** | `M2` (`LV=0.8799, MYO=0.7985, RV=0.8547`) | `B2` (`0.6103` macro / `0.6246` wt) | Matched seeds & frozen protocol |
| **Prompt consistency TTA** | `M3` (`LV=0.8800, MYO=0.7983, RV=0.8544`) | `B3` (`0.6118` macro / `0.6290` wt) | Box perturbation consistency (no GT) |
| **Combined label-free TTA** | `M4`/`M5` (`LV=0.8800, MYO=0.7986, RV=0.8547`) | `B4` (`0.6117` macro / `0.6262` wt) | Unified backend serves `M5_TTA` & `B2–B8` |
| **Parameter-efficient frozen ViT-B** | `70,208` trainable adapter params (`0.0748%`) | `70,208` trainable adapter params (`0.0748%`) | Backbone frozen verified at runtime |
| **Dice & physical HD95 metrics** | Reported per structure (`LV`, `MYO`, `RV`) | Reported in physical mm (`LOSO` + external) | `docs/P5_STATISTICAL_VALIDATION_REPORT.md` |
| **Negative transfer & AUROC audit** | `5,688` saved obs + `960` stress-test obs | `2,184` replayed slices (`B8 AUROC=0.5153`, `AUPRC=0.2364`) | `docs/P1_B8_DECISION_PARITY_REPORT.md`, `docs/P5_NEGATIVE_TRANSFER_ANALYSIS.md` |
| **Exact episodic rollback** | `100%` verified (`try/finally`, exception-tested) | `100%` verified (`try/finally`, exception-tested) | `25/25` tests + live GPU `rollback_verified=true` |
| **Unified local offline FastAPI backend** | `LV/MYO/RV`, `M5_TTA`, `M1`, `locator`, native `.nii.gz` | `whole_gland`, `B0–B8`, `L0/L3/L5`, native `.nii.gz` | Verified offline in `unshare -rn` (`docs/P6_OFFLINE_INFERENCE_REPORT.md`) |

## 2. Partially Completed Requirements

| Requirement | Status & Exact Gap |
|---|---|
| **nnU-Net baseline** | Evaluated for both organs (`M12` cardiac 2D `50ep`; prostate 2D `100ep`, 6-site macro `0.8251`), but epoch budgets were reduced from default `1000ep` for a 6 GB laptop GPU; prostate run is `seed=42` only; cardiac `M12` is `INCOMPATIBLE_PROTOCOL` against Full et al. (2020) Table 6 (`±2%`). |
| **Automatic label-free localization** | Implemented strictly label-free for both organs. For prostate, coarse `128×128` 2D `L0` localization is the primary accuracy bottleneck (`0.6284` vs `0.9391` oracle-box `B1`). Inference-only `L3` (`+7.71 pp`) and `L5` (`+8.77 pp`, SAML) substantially improve results without retraining, while a `~22 pp` gap to oracle remains. |
| **Safety gate harm discrimination** | **Software rollback:** `PASS` (`100%` verified). **Discrimination:** `PARTIAL` — cardiac `M8` logistic gate skipped `30/36` evaluation cells (disabled online); prostate P1-corrected `B8` matches the frozen benchmark (`2,183/2,184` exact replay parity) but exhibits near-chance cross-site AUROC (`0.5153`). |
| **LOVO across both organs** | Cardiac uses true 4-vendor LOVO (`A, B, C, D`). Public prostate metadata lacks scanner vendor labels, so evaluation uses 6-site LOSO (`5` outer sites have per-slice CSVs; `HK` per-slice CSV unavailable). |
| **Published baseline `±2%` comparison** | Checked for cardiac vs Full et al. (2020) Table 6 (`7/12` pass `±2 pp`, protocol mismatch disclosed); no single reference table specified for prostate in `md4.pdf`. |

## 3. Missing Mandatory / Ideal Requirements (Disclosed Honestly)
- Full `1000`-epoch `nnU-Net v2` 3D/2D 5-fold runs across 3 seeds (exceeds laptop RTX 3050 6 GB compute budget).
- Multi-seed `DecoderFT` prostate runs (currently `seed=42`).
- Complete per-slice decision CSV for prostate `HK` outer fold.
- Final written university capstone paper / thesis (outside backend repository scope).
- *Note:* `M&Ms` appears in the upstream MedSAM pretraining inventory (disclosed foundation-model exposure).

## 4. Optional Supplementary Experiments (Kept Strictly Separate From Core MD4 Workflow)
These supplementary audits do **not** alter backend defaults and are **not** required to run the backend:
- **Prostate158 confirmatory external validation (`N = 18`, excl. prior pilot `001`):** `L0_B1=0.6789` → `L3_B1=0.7072` (`+2.83 pp`), `L5_B1=0.7144` (`+3.55 pp`), `L5_B8=0.7181` (`+3.92 pp`, `-3.96 mm` HD95), `nnU-Net fold_1=0.8229`, `Oracle_pad4_B1=0.9412`, `mask_disagreement AUROC@.005=0.6667` vs `B8_drift=0.5321`.
- **Sunnybrook Cardiac external audit (`N = 45`, `RV = 0`, legacy prior use disclosed):** Native export dropped (`fold_C LV=0.519`, `fold_D LV=0.354`) vs `Oracle_B1=0.862–0.869`; exploratory orientation diagnosis (`rot90_flip1`) identified an axis-convention mismatch (`46–79% → 97.3–99.3%` recall). No Sunnybrook-specific transforms are baked into the backend.
- **P9 expected-gain safety modeling:** Research-only offline analysis (`docs/P12_CONSOLIDATED_RESEARCH_SUMMARY.md`).
