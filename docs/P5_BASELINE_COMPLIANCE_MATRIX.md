# P5 — MD4 Assignment & Baseline Compliance Matrix

**Project:** SAFE-MedSAM (*Segment Anything for Medicine Across Hospitals: Label-Free Test-Time Adaptation of MedSAM to New Scanners*)  
**Evaluation Standard:** Strict academic audit — code existence alone does NOT count as compliance.

| Requirement | Cardiac M&Ms (`cardiac-mri`) | Prostate Multi-Site (`prostate-mri`) | Status | Evidence & Remaining Gap |
|---|---|---|---|---|
| **MedSAM zero-shot baseline** | `M0` (`3/3` seeds, `N=316`, `LV=0.8682, MYO=0.4857, RV=0.8487`) | `B0` (`5` outer LOSO `0.5969` macro / `0.6180` wt; `HK` `0.7564`) | **PASS** | Verified in `FINAL_3SEED_RESULTS_REPORT.md` & `aggregate_statistics.json`. |
| **MedSAM fine-tuning / adapter training** | `M1` adapter (`70K`, `LV=0.8797, MYO=0.7974, RV=0.8543`); `M13_dec` (`4.06M`) | `B1` adapter (`70K`, `0.6062` macro); `DecoderFT` (`~4.06M`, `0.6909` 6-site macro) | **PASS** | Both `70K` adapter and `4.06M` decoder-FT baselines evaluated; `DecoderFT` prostate is `seed=42` only. |
| **nnU-Net baseline** | `M12` nnUNetv2 2D `50ep` (`3/3` seeds, `LV=0.8951, MYO=0.8161, RV=0.8546`) | `nnU-Net v2 2D 100ep` (`6`-site macro `0.8251`, `116`-pt wt `0.8357`, `seed=42`) | **PARTIAL** | Implemented & evaluated, but reduced epochs (`50ep`/`100ep` vs default `1000ep`) to fit 6 GB VRAM; prostate `seed=42` only; cardiac `M12` is `INCOMPATIBLE_PROTOCOL` vs Full et al. (2020) Table 6 (`±2%`). |
| **TENT-style entropy minimization** | `M2` (`LV=0.8799, MYO=0.7985, RV=0.8547`) | `B2` (`0.6103` macro / `0.6246` wt) | **PASS** | Matched protocol & seeds. |
| **Prompt consistency TTA** | `M3` (`LV=0.8800, MYO=0.7983, RV=0.8544`) | `B3` (`0.6118` macro / `0.6290` wt) | **PASS** | Label-free box perturbation consistency. |
| **Combined label-free TTA** | `M4/M5` (`LV=0.8800, MYO=0.7986, RV=0.8547`) | `B4` (`0.6117` macro / `0.6262` wt; matched 3-seed `B4-B1 = -0.0029`, n.s.) | **PASS** | Modest positive cardiac gain; site-dependent prostate gain. |
| **Adapter-only parameter efficiency** | `70,208` trainable params (`0.0748%` of ViT-B) | `70,208` trainable params (`0.0748%` of ViT-B) | **PASS** | Frozen ViT-B encoder & prompt encoder verified. |
| **Automatic label-free localization** | Per-vendor `locator_best.pth` (`LV/MYO/RV`) | `CoarseProstateUNet` (`128×128`, `~136K`) | **PARTIAL** | Implemented & strictly label-free; **prostate coarse locator is the dominant error bottleneck** (`~0.62` auto vs `0.9209` oracle-box Dice). |
| **Safety gate & rollback** | `M8` logistic (`30/36` cells skipped online; disabled online) | `B7` catastrophe + P1-corrected `B8` linear z (`AUROC = 0.5153`, `B8-B4 = +0.0000` n.s.) | **PARTIAL** | **Software rollback:** `100%` exact verified (`PASS`). **Harm discrimination:** weak / inconsistent (`B8` near-chance, `M8` underpowered). |
| **Leave-One-Vendor-Out (LOVO)** | True 4-vendor LOVO (`A, B, C, D`, `N=316`) | **N/A** (SAML CSV lacks scanner vendor metadata; **LOSO only**) | **PARTIAL** | Cardiac = true LOVO; Prostate = 6-site LOSO (`5` outer sites have per-slice CSVs; `HK` missing per-slice CSV). |
| **Dice & HD95 metrics** | Reported across `LV/MYO/RV` (`mean ± std`) | Reported across 5 outer + 6-site tables (`mm`) | **PASS** | Consistent units & aggregation explicitly labeled. |
| **Negative transfer & AUROC** | Audited (`5,688` obs + `960` GPU stress-test obs) | Audited (`2,184` slices; `B8 AUROC=0.5153`, `AUPRC=0.2364`) | **PASS** | Honest negative results disclosed without suppression. |
| **External untouched validation** | Not yet performed (`M&Ms` disclosed as MedSAM-pretrained!) | `Prostate158 test/001` (`n=1`, `B1=0.6735`, `B8=0.6679`, `nnU-Net=0.5999`) | **PARTIAL** | Single external prostate case only; multi-case external cohorts (`M&Ms-2`, `ACDC`, full `Prostate158`) remain future work. |
| **Published baseline `±2%` check** | Checked vs Full et al. (2020) T6 (`INCOMPATIBLE_PROTOCOL`: `7/12` pass `±2 pp`) | Unspecified target table in `md4.pdf` | **PARTIAL** | Transparently disclosed in `FINAL_3SEED_RESULTS_REPORT.md` & `prostate-mri` README. |
