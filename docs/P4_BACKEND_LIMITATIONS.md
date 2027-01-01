# P4 — Backend Technical Limitations

1. **Single-slice HTTP inference:** `/api/segment` and `/api/adapt` process one requested 2D slice (and cardiac frame index) per request. Export packs that slice into a native-geometry zero-padded NIfTI volume; full-volume 3D batch segmentation is not claimed for the HTTP API.
2. **Single worker (`--workers 1`):** Deliberately enforced so one GPU lock governs the 6 GB RTX 3050 without concurrent model duplication.
3. **No DICOM ingestion:** Only `.nii` and `.nii.gz` are supported and tested.
4. **No automated organ classifier:** Callers must explicitly pass `organ: "cardiac"` or `organ: "prostate"`.
5. **Localhost default (`127.0.0.1:8000`):** No user authentication/TLS; designed for local research workstations, not public internet exposure.
6. **External dependencies required locally:** `medsam_vit_b.pth` and trained organ weights must be restored locally before GPU inference; prostate weights are not yet distributed via GitHub Releases.
7. **Simulated OOM test:** OOM recovery was verified via controlled mocked `RuntimeError("CUDA out of memory. Simulated test")` without deliberately exhausting physical GPU memory.
