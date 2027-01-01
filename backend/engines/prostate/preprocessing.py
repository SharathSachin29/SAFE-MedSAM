"""Prostate V1/V2 NIfTI loading, normalization, and skimage MedSAM preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
from skimage import transform

from backend.core.exceptions import ValidationError

PROSTATE_LABEL_MAP = {0: "BG", 1: "whole_gland"}


@dataclass(frozen=True)
class ProstateSliceContext:
    slice_hw: np.ndarray
    orig_shape: Tuple[int, ...]
    orig_affine: np.ndarray
    orig_header: nib.Nifti1Header
    orig_zooms: Tuple[float, float, float]
    orig_axcodes: Tuple[str, ...]
    xform_to_orig: np.ndarray
    canon_shape_3d: Tuple[int, int, int]
    slice_index_used: int


def normalize_prostate_slice(
    slice_2d: np.ndarray,
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
    as_uint8: bool = True,
) -> np.ndarray:
    """Exact SAFE-MedSAM prostate p0.5-p99.5 nonzero percentile normalization."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    nz = arr[arr > 0]
    ref = nz if nz.size >= 16 else arr.ravel()
    lo = float(np.percentile(ref, lower_pct))
    hi = float(np.percentile(ref, upper_pct))
    if hi <= lo:
        hi = lo + 1e-6
    norm01 = (np.clip(arr, lo, hi) - lo) / (hi - lo)
    if as_uint8:
        return np.round(norm01 * 255.0).astype(np.uint8)
    return norm01.astype(np.float32)


def load_prostate_slice(
    nifti_path: Path,
    slice_index: Optional[int] = None,
    frame_index: int = 0,
) -> ProstateSliceContext:
    """Load 3D prostate T2w NIfTI, reorient to closest canonical RAS+, retain inverse transform."""
    nii = nib.load(str(nifti_path))
    arr_orig = np.asarray(nii.dataobj, dtype=np.float32)
    if arr_orig.ndim != 3:
        raise ValidationError(
            f"Expected 3D NIfTI volume for prostate MRI, got shape {list(arr_orig.shape)} (ndim={arr_orig.ndim}).",
            code="unsupported_dimensions",
        )
    if frame_index != 0:
        raise ValidationError(
            f"frame_index={frame_index} is invalid for 3D prostate MRI (only frame_index=0 allowed).",
            code="invalid_frame_index",
        )

    ref_aff = nii.affine.copy()
    ref_hdr = nii.header.copy()
    zooms_raw = nii.header.get_zooms()[:3]
    ref_zooms = (float(zooms_raw[0]), float(zooms_raw[1]), float(zooms_raw[2]) if len(zooms_raw) > 2 else 1.0)
    orig_axcodes = tuple(str(c) for c in nib.orientations.aff2axcodes(ref_aff))

    orig_ornt = nib.orientations.io_orientation(ref_aff)
    canon_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    xform_to_canon = nib.orientations.ornt_transform(orig_ornt, canon_ornt)
    canon_vol = nib.orientations.apply_orientation(arr_orig, xform_to_canon)
    xform_to_orig = nib.orientations.ornt_transform(canon_ornt, orig_ornt)

    num_z = int(canon_vol.shape[2])
    if slice_index is None:
        zi = num_z // 2
    else:
        if slice_index < 0 or slice_index >= num_z:
            raise ValidationError(
                f"slice_index={slice_index} out of bounds for prostate volume with {num_z} slices (valid: 0..{num_z-1}).",
                code="invalid_slice_index",
                detail={"slice_index": slice_index, "num_slices": num_z},
            )
        zi = int(slice_index)

    sl = np.ascontiguousarray(canon_vol[:, :, zi], dtype=np.float32)
    return ProstateSliceContext(
        slice_hw=sl,
        orig_shape=tuple(int(s) for s in arr_orig.shape),
        orig_affine=ref_aff,
        orig_header=ref_hdr,
        orig_zooms=ref_zooms,
        orig_axcodes=orig_axcodes,
        xform_to_orig=xform_to_orig,
        canon_shape_3d=tuple(int(s) for s in canon_vol.shape),
        slice_index_used=zi,
    )


def prepare_prostate_locator_input(slice_2d: np.ndarray, size: int = 128) -> np.ndarray:
    norm = normalize_prostate_slice(slice_2d, as_uint8=False)
    img_s = transform.resize(norm, (size, size), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    return img_s[None, None]


def preprocess_prostate_for_medsam(
    image: np.ndarray,
    target_size: int = 1024,
    cast_uint8: bool = True,
) -> torch.Tensor:
    """Exact SAFE-MedSAM prostate skimage bicubic uint8 preprocessing."""
    img_3c = np.repeat(image[:, :, None], 3, axis=-1) if image.ndim == 2 else image[:, :, :3]
    resized = transform.resize(img_3c, (target_size, target_size), order=3, preserve_range=True, anti_aliasing=True)
    if cast_uint8:
        resized = resized.astype(np.uint8)
    denom = float(np.clip(resized.max() - resized.min(), a_min=1e-8, a_max=None))
    img_norm = (resized - resized.min()) / denom
    return torch.from_numpy(img_norm).float().permute(2, 0, 1).unsqueeze(0).contiguous()


def extract_prostate_box(
    prob_2d: np.ndarray,
    orig_hw: Tuple[int, int],
    threshold: float = 0.35,
    min_area: int = 20,
    pad: int = 12,
    largest_cc: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    h, w = orig_hw
    mask = prob_2d > threshold
    if largest_cc and mask.any():
        from scipy import ndimage

        lbl, n_cc = ndimage.label(mask)
        if n_cc > 1:
            sizes = np.bincount(lbl.ravel())[1:]
            mask = lbl == (int(np.argmax(sizes)) + 1)
    ys, xs = np.where(mask)
    if ys.size < min_area:
        return None
    a, b = prob_2d.shape
    x1 = max(0, int(np.floor(xs.min() * w / b)) - pad)
    y1 = max(0, int(np.floor(ys.min() * h / a)) - pad)
    x2 = min(w, int(np.ceil((xs.max() + 1) * w / b)) + pad)
    y2 = min(h, int(np.ceil((ys.max() + 1) * h / a)) + pad)
    return (x1, y1, x2, y2) if (x2 > x1 and y2 > y1) else None


def interpolate_volume_boxes_l5(
    boxes: Sequence[Optional[Tuple[int, int, int, int]]],
    max_gap: int = 2,
) -> List[Optional[Tuple[int, int, int, int]]]:
    """Research-only P8 L5 volume-context filter: longest contiguous z-run (gaps <= max_gap) with linear gap fill.

    Operates strictly on one single patient volume with zero cross-patient state.
    """
    out: List[Optional[Tuple[int, int, int, int]]] = [None] * len(boxes)
    det = [i for i, b in enumerate(boxes) if b is not None]
    if not det:
        return out
    runs: List[List[int]] = [[det[0]]]
    for i in det[1:]:
        if i - runs[-1][-1] <= max_gap + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    best = max(runs, key=len)
    for i in best:
        out[i] = boxes[i]
    for a, b in zip(best[:-1], best[1:]):
        if b - a > 1:
            ba = np.asarray(boxes[a], dtype=np.float32)
            bb = np.asarray(boxes[b], dtype=np.float32)
            for k in range(a + 1, b):
                t = (k - a) / float(b - a)
                bk = np.round((1.0 - t) * ba + t * bb).astype(int)
                out[k] = (int(bk[0]), int(bk[1]), int(max(bk[0] + 1, bk[2])), int(max(bk[1] + 1, bk[3])))
    return out


def scale_box_to_1024(box: Sequence[float], orig_h: int, orig_w: int, target_size: int = 1024) -> np.ndarray:
    arr = np.asarray(box, dtype=np.float32).reshape(-1, 4)
    scale = np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
    return (arr / scale) * float(target_size)


def generate_perturbed_boxes_1024(
    box_1024: Sequence[float],
    num_perturbations: int = 2,
    max_shift_frac: float = 0.05,
    max_scale_frac: float = 0.05,
    seed: int = 42,
) -> List[Tuple[int, int, int, int]]:
    rng = np.random.default_rng(seed)
    out: List[Tuple[int, int, int, int]] = []
    h, w = 1024, 1024
    x1, y1, x2, y2 = [float(v) for v in box_1024[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    for _ in range(num_perturbations):
        dx = rng.uniform(-max_shift_frac, max_shift_frac) * bw
        dy = rng.uniform(-max_shift_frac, max_shift_frac) * bh
        sx = 1.0 + rng.uniform(-max_scale_frac, max_scale_frac)
        sy = 1.0 + rng.uniform(-max_scale_frac, max_scale_frac)
        nw, nh = max(2.0, bw * sx), max(2.0, bh * sy)
        nx1 = max(0, min(w - 2, int(round(cx + dx - 0.5 * nw))))
        ny1 = max(0, min(h - 2, int(round(cy + dy - 0.5 * nh))))
        nx2 = max(nx1 + 1, min(w, int(round(cx + dx + 0.5 * nw))))
        ny2 = max(ny1 + 1, min(h, int(round(cy + dy + 0.5 * nh))))
        out.append((nx1, ny1, nx2, ny2))
    return out
