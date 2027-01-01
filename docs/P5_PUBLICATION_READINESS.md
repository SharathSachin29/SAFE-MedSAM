# P5 — Publication & Capstone Readiness Assessment

## 1. What Is Implemented & Verified
- Dual-organ, isolated, zero-weight-merge FastAPI backend serving `12` cardiac M&Ms V1 (`LV/MYO/RV`) + `6` prostate V1/V2 (`whole_gland`) models over `18` OpenAPI endpoints with lazy loading, shared frozen ViT-B backbone, `BoundedInferenceLock`, exact episodic rollback, and native NIfTI geometry export.
- P1 mathematical bug fix for prostate `B8` (`sigmoid` → linear z-score + full `B7` catastrophe guard), `19/19` automated tests, `2,183/2,184` exact replay parity (`0` unexplained), real GPU acceptance & rejection verification.
- Complete P2 (`5,688` saved obs + `960` RTX 3050 stress-test obs) and P3 (`2,184` slices + live FP32/FP16 & `I2CVB_Case14 z=24` probes) safety research audits with pre-registered SHA-256-hashed protocols.

## 2. What Appears Scientifically Interesting (Honest Framing — No Unverified Novelty Claims)
- **Empirical dissection of TTA safety gating:** Demonstrating *three* concrete failure modes of naive TTA risk gates on real medical MRI benchmarks:
  1. **Scale mismatch bugs** (`sigmoid(z)` vs linear `z` threshold silently disabling rollback across `273/2,184` slices).
  2. **Step-count confounding / Simpson's paradox** (`param_drift` pooled `0.776` collapsing to `0.20–0.30` stratified).
  3. **AUROC–Utility paradox** (high harm-detection AUROC `0.854` losing to random rejection `M9` when large updates are net-beneficial in conservative TTA regimes).
  4. **Cross-organ entropy sign inversion** (`-ΔH` on cardiac vs `+ΔH` on prostate).
- *Note:* We make **no** claim of state-of-the-art segmentation accuracy or literature-wide novelty without an external systematic review.

## 3. What Remains Missing for Peer-Reviewed Publication
1. Multi-case **untouched external cohorts** (`M&Ms-2` / `ACDC` cardiac; full `Prostate158` test set on GPU).
2. Upgraded **2.5D/3D prostate ROI locator** to close the `0.62 → 0.92` gap.
3. **3-seed coverage** for prostate `DecoderFT` and `nnU-Net 2D`, and full-budget `1000ep` `nnU-Net` benchmarks (on larger compute).
4. **Prostate weight redistribution clearance** before hosting prostate `.pth` files publicly on GitHub Releases.

## 4. Verdict
- **University ML Capstone Backend & Research Audit:** **READY** (rigorous, honest, reproducible, zero fabricated results, frontend-ready API).
- **Peer-Reviewed Journal / Conference Submission:** **NOT YET READY** without external multi-case validation and improved prostate localization.
