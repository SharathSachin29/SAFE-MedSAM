# Known Limitations & Disclosures — SAFE-MedSAM

1. **Research Prototype Only:** Not cleared for clinical diagnosis, prognosis, or treatment planning.
2. **Single-Slice 2D Inference per Request:** Current REST API segments one selected 2D slice (within a 3D or 4D volume) per call and packs it back into native 3D NIfTI geometry. It must **not** be presented as automated full-3D volumetric segmentation.
3. **Explicit Organ Selection Required:** No organ-classification model is integrated; users must explicitly select `cardiac` or `prostate`. A valid NIfTI file does not verify its anatomy.
4. **No Live Ground-Truth Metrics:** Dice and HD95 are never reported for uploaded scans without independently provided ground truth.
5. **Cardiac `M8` Safety Gate Omitted Online & P2 Negative Result:** `M8` skipped `30/36` cells under vendor shift. In P2, simple zero-parameter detectors (`P2-A..F`) hit `AUROC@.005 = 0.76–0.85` yet lost to `M5` and matched-coverage random `M9` at conservative `1`-step `lr=1e-4` TTA. `param_drift` collapsed to `AUROC@.010 = 0.20–0.30` in stratified GPU stress tests.
6. **Prostate `B8` Safety Gate Discrimination (P1-Fixed):** After fixing the P1 `sigmoid(z)` threshold bug (`2,183/2,184` exact replay parity), `B8` still shows near-chance harm ranking (`AUROC = 0.5153`, `AUPRC = 0.2364` vs `0.2317` prevalence) and narrow drift variance (`CV = 2.51%`). Do not treat `b8_risk_display_sigmoid` or `b8_risk_score` as a calibrated clinical probability.
7. **Cross-Organ Entropy Sign Flip:** Cardiac harm correlates with `-entropy_delta` (`pre - post`), whereas prostate harm correlates with `+entropy_delta` (`post - pre`).
8. **Missing Prostate `HK` Per-Slice Logs:** `0` `per_slice_decisions.csv` files exist for `HK`; slice-level safety replay covers `5` outer LOSO sites (`2,184` slices) only.
9. **Prostate Localization Bottleneck:** Coarse `128×128` 2D locator misses apex/base slices relative to the `0.9209` oracle-box upper bound.
10. **Prostate Weights Redistribution:** Cardiac M&Ms V1 weights are published on `SharathSachin29/cardiac-mri` (`v1.0.0` release); prostate V1/V2 weights are **not** currently hosted on GitHub Releases and must be restored from authorized local archives.
11. **LOSO vs LOVO (Prostate):** SAML prostate metadata lacks scanner vendor labels; prostate results are strictly Leave-One-Site-Out (`LOSO`).
12. **No DICOM Support / No Custom Frontend Yet:** Only `.nii`/`.nii.gz` supported; Swagger UI `/docs` ready for future React/Next.js frontend phase.
13. **Single-Worker Execution:** Designed for 6 GB VRAM safety (`--workers 1`, one active GPU request at a time).
14. **Dataset Pretraining & Licensing:** M&Ms appears in MedSAM's supplementary pretraining inventory (Ma et al., 2024). Raw medical datasets (M&Ms, SAML, Prostate158) are excluded.
