# Known Limitations & Disclosures — SAFE-MedSAM

1. **Research Prototype Only:** Not cleared for clinical diagnosis, prognosis, or treatment planning.
2. **Single-Slice 2D Inference per Request:** Current REST API segments one selected 2D slice (within a 3D or 4D volume) per call and packs it back into native 3D NIfTI geometry. It must **not** be presented as automated full-3D volumetric segmentation.
3. **Explicit Organ Selection Required:** No organ-classification model is integrated; users must explicitly select `cardiac` or `prostate`. A valid NIfTI file does not verify its anatomy.
4. **No Live Ground-Truth Metrics:** Dice and HD95 are never reported for uploaded scans without independently provided ground truth.
5. **Cardiac `M8` Safety Gate Omitted Online:** Across the 3-seed M&Ms benchmark, the learned 11-feature logistic gate skipped `30/36` cells under vendor shift. The backend reports zero-parameter signals (`prompt_stability`, `area_change`, `mask_disagreement`, `post_entropy`, `param_drift`) transparently instead.
6. **Prostate `B8` Safety Gate Discrimination:** Across the 6-site LOSO benchmark, `B8` showed weak cross-site discrimination (mean outer-site AUROC `0.5153`). Do not treat `b8_risk_score` as a calibrated clinical probability.
7. **Prostate Localization Bottleneck:** Coarse `128×128` 2D locator can miss apex/base slices relative to the `0.9209` oracle-box upper bound.
8. **Prostate Weights Redistribution:** Cardiac M&Ms V1 weights are published on `SharathSachin29/cardiac-mri` (`v1.0.0` release); prostate V1/V2 weights are **not** currently hosted on GitHub Releases and must be restored from authorized local archives.
9. **No DICOM Support:** Only `.nii` and `.nii.gz` NIfTI volumes are supported.
10. **No Custom Frontend Yet:** Backend is frontend-ready (Swagger UI at `/docs`, OpenAPI JSON, CORS), awaiting dedicated React/Next.js frontend phase.
11. **Single-Worker Execution:** Designed for 6 GB VRAM safety with one active GPU inference operation at a time; not tuned for high-throughput multi-user hospital deployment.
12. **Dataset Pretraining & Licensing:** M&Ms appears in MedSAM's supplementary pretraining inventory (Ma et al., 2024). Raw medical datasets (M&Ms, SAML, Prostate158) are excluded and must be obtained directly from official sources.
