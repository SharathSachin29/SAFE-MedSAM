"""Cardiac M&Ms V1 NIfTI reorientation, normalization, and MedSAM tensor preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from backend.core.exceptions import ValidationError

CARDIAC_LABEL_MAP = {0: "BG", 1: "LV", 2: "MYO", 3: "RV"}
CARDIAC_STRUCTS: Tuple[Tuple[int, str], ...] = ((1, "LV"), (2, "MYO"), (3, "RV"))


@dataclass(frozen=True)
class CardiacSliceContext:
    slice_hw: np.ndarray
    orig_shape: Tuple[int, ...]
    orig_affine: np.ndarray
    orig_header: nib.Nifti1Header
    orig_zooms: Tuple[float, float, float]
    orig_axcodes: Tuple[str, ...]
    xform_to_orig: np.ndarray
    short_axis_in_ras: int
    ras_hwz_shape: Tuple[int, int, int]
    frame_used: int
    slice_index_used: int


def normalize_cardiac_slice(
    slice_2d: np.ndarray,
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
    as_uint8: bool = True,
) -> np.ndarray:
    """Exact SAFE-MedSAM-MnMs nonzero percentile normalization."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    nz = arr[arr > 0]
    ref = nz if nz.size >= 16 else arr.ravel()
    lo = float(np.percentile(ref, lower_pct))
    hi = float(np.percentile(ref, upper_pct))
    if hi <= lo:
        hi = lo + 1e-6
    norm01 = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    if as_uint8:
        return np.round(norm01 * 255.0).astype(np.uint8)
    return norm01.astype(np.float32)


def load_cardiac_slice(
    nifti_path: Path,
    frame_index: int = 0,
    slice_index: Optional[int] = None,
) -> CardiacSliceContext:
    """Load 3D/4D NIfTI, reorient to canonical RAS, validate indices, retain exact inverse transform."""
    nii = nib.load(str(nifti_path))
    arr = np.asarray(nii.dataobj, dtype=np.float32)
    if arr.ndim == 4:
        if frame_index < 0 or frame_index >= arr.shape[3]:
            raise ValidationError(
                f"frame_index={frame_index} out of bounds for cardiac volume with {arr.shape[3]} frames (valid: 0..{arr.shape[3]-1}).",
                code="invalid_frame_index",
                detail={"frame_index": frame_index, "num_frames": int(arr.shape[3])},
            )
        fi = int(frame_index)
        vol = arr[:, :, :, fi]
    elif arr.ndim == 3:
        if frame_index != 0:
            raise ValidationError(
                f"frame_index={frame_index} is invalid for a 3D cardiac volume (only frame_index=0 allowed).",
                code="invalid_frame_index",
                detail={"frame_index": frame_index, "num_frames": 1},
            )
        fi = 0
        vol = arr
    else:
        raise ValidationError(
            f"Expected 3D or 4D NIfTI volume for cardiac MRI, got shape {list(arr.shape)}.",
            code="unsupported_dimensions",
        )

    ref_aff = nii.affine.copy()
    ref_hdr = nii.header.copy()
    zooms_raw = nii.header.get_zooms()[:3]
    ref_zooms = (float(zooms_raw[0]), float(zooms_raw[1]), float(zooms_raw[2]) if len(zooms_raw) > 2 else 1.0)
    orig_axcodes = tuple(str(c) for c in nib.orientations.aff2axcodes(ref_aff))

    orig_ornt = nib.orientations.io_orientation(ref_aff)
    canon_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    xform_to_ras = nib.orientations.ornt_transform(orig_ornt, canon_ornt)
    ras_vol = nib.orientations.apply_orientation(vol, xform_to_ras)
    sa = int(np.argmin(ras_vol.shape))
    vol_hwz = np.moveaxis(ras_vol, sa, 2) if sa != 2 else ras_vol

    num_z = int(vol_hwz.shape[2])
    if slice_index is None:
        zi = num_z // 2
    else:
        if slice_index < 0 or slice_index >= num_z:
            raise ValidationError(
                f"slice_index={slice_index} out of bounds for {num_z} short-axis slices (valid: 0..{num_z-1}).",
                code="invalid_slice_index",
                detail={"slice_index": slice_index, "num_slices": num_z},
            )
        zi = int(slice_index)

    sl = np.ascontiguousarray(vol_hwz[:, :, zi])
    xform_to_orig = nib.orientations.ornt_transform(canon_ornt, orig_ornt)
    return CardiacSliceContext(
        slice_hw=sl,
        orig_shape=tuple(int(s) for s in arr.shape),
        orig_affine=ref_aff,
        orig_header=ref_hdr,
        orig_zooms=ref_zooms,
        orig_axcodes=orig_axcodes,
        xform_to_orig=xform_to_orig,
        short_axis_in_ras=sa,
        ras_hwz_shape=(int(vol_hwz.shape[0]), int(vol_hwz.shape[1]), num_z),
        frame_used=fi,
        slice_index_used=zi,
    )


def prepare_locator_input(slice_hw: np.ndarray) -> np.ndarray:
    """Exact cv2 linear 128x128 input for CoarseCardiacUNet."""
    return cv2.resize(normalize_cardiac_slice(slice_hw, as_uint8=False), (128, 128), interpolation=cv2.INTER_LINEAR)[None, None]


def preprocess_slice_medsam_gpu(
    slice_u8_hw: np.ndarray,
    device: str = "cuda",
    target_size: int = 1024,
) -> torch.Tensor:
    """Exact SAFE-MedSAM-MnMs GPU bicubic resize to (1, 3, 1024, 1024) in [0, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(slice_u8_hw)).to(device=device, dtype=torch.float32)
    t = t.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    if t.shape[-2:] != (target_size, target_size):
        t = F.interpolate(t, size=(target_size, target_size), mode="bicubic", align_corners=False, antialias=True)
    t = t.clamp(0.0, 255.0)
    t = (t - t.min()) / (t.max() - t.min()).clamp_min(1e-8)
    return t


def extract_box_from_prob(
    prob_2d: np.ndarray,
    orig_hw: Tuple[int, int],
    threshold: float = 0.35,
    min_area: int = 8,
    pad_px: int = 6,
) -> Optional[Tuple[int, int, int, int]]:
    h, w = orig_hw
    ys, xs = np.where(prob_2d > threshold)
    if ys.size < min_area:
        return None
    a, b = prob_2d.shape
    x1 = max(0, int(np.floor(xs.min() * w / b)) - pad_px)
    y1 = max(0, int(np.floor(ys.min() * h / a)) - pad_px)
    x2 = min(w, int(np.ceil((xs.max() + 1) * w / b)) + pad_px)
    y2 = min(h, int(np.ceil((ys.max() + 1) * h / a)) + pad_px)
    return (x1, y1, x2, y2) if (x2 > x1 and y2 > y1) else None


def scale_box_to_1024(box_xyxy: Sequence[float], orig_hw: Tuple[int, int]) -> List[float]:
    h, w = float(orig_hw[0]), float(orig_hw[1])
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    return [x1 * 1024.0 / w, y1 * 1024.0 / h, x2 * 1024.0 / w, y2 * 1024.0 / h]
