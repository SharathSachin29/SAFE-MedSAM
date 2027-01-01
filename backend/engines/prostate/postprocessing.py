"""Native-geometry prostate NIfTI mask reconstruction (whole_gland=1)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from backend.engines.prostate.preprocessing import ProstateSliceContext


def pack_prostate_slice_to_native_nifti(
    mask_hw: np.ndarray,
    ctx: ProstateSliceContext,
    output_path: Path,
) -> Path:
    canon_mask = np.zeros(ctx.canon_shape_3d, dtype=np.uint8)
    canon_mask[:, :, ctx.slice_index_used] = (mask_hw > 0).astype(np.uint8)
    native_mask = nib.orientations.apply_orientation(canon_mask, ctx.xform_to_orig).astype(np.uint8)
    if native_mask.shape != ctx.orig_shape:
        raise RuntimeError(f"Prostate native mask shape mismatch: {native_mask.shape} != {ctx.orig_shape}")

    mask_nii = nib.Nifti1Image(native_mask, ctx.orig_affine, header=ctx.orig_header)
    mask_nii.header.set_zooms(ctx.orig_zooms)
    mask_nii.set_data_dtype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(mask_nii, str(output_path))
    return output_path
