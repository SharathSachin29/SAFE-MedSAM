"""Native-geometry cardiac NIfTI mask reconstruction (LV=1, MYO=2, RV=3)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from backend.engines.cardiac.preprocessing import CARDIAC_STRUCTS, CardiacSliceContext


def pack_cardiac_slice_to_native_nifti(
    masks_3hw: np.ndarray,
    ctx: CardiacSliceContext,
    output_path: Path,
) -> Path:
    """Pack predicted 2D slice masks (3, H, W) into exact native 3D NIfTI geometry."""
    vol3_shape = tuple(ctx.orig_shape[:3])
    orig_ornt = nib.orientations.io_orientation(ctx.orig_affine)
    canon_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    ras_shape = list(
        nib.orientations.apply_orientation(
            np.empty(vol3_shape, dtype=np.uint8),
            nib.orientations.ornt_transform(orig_ornt, canon_ornt),
        ).shape
    )
    sa_len = ras_shape.pop(ctx.short_axis_in_ras)
    vol_hwz_mask = np.zeros((*ras_shape, sa_len), dtype=np.uint8)
    for cid, _ in CARDIAC_STRUCTS:
        vol_hwz_mask[masks_3hw[cid - 1] > 0, ctx.slice_index_used] = cid

    ras_mask = np.moveaxis(vol_hwz_mask, 2, ctx.short_axis_in_ras) if ctx.short_axis_in_ras != 2 else vol_hwz_mask
    native_mask = nib.orientations.apply_orientation(ras_mask, ctx.xform_to_orig).astype(np.uint8)
    if native_mask.shape != vol3_shape:
        raise RuntimeError(f"Cardiac native mask shape mismatch: {native_mask.shape} != {vol3_shape}")

    mask_nii = nib.Nifti1Image(native_mask, ctx.orig_affine, header=ctx.orig_header)
    mask_nii.header.set_zooms(ctx.orig_zooms)
    mask_nii.set_data_dtype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(mask_nii, str(output_path))
    return output_path
