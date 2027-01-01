"""Safe NIfTI upload validation, gzip bomb guard, and metadata extraction."""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import Any, Dict, Tuple

import nibabel as nib
import numpy as np

from backend.core.exceptions import PayloadTooLargeError, ValidationError


def validate_nifti_filename(filename: str) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    if lower.endswith(".nii"):
        return ".nii"
    raise ValidationError(
        "Unsupported file format. Only .nii and .nii.gz NIfTI volumes are supported (DICOM is not currently supported).",
        code="unsupported_file_format",
        detail={"filename": Path(filename or "").name},
    )


def check_gzip_decompressed_size(raw: bytes, max_decompressed_bytes: int) -> None:
    """Stream-decompress in bounded chunks to prevent gzip bombs without loading full data into RAM."""
    total = 0
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
            while True:
                chunk = gz.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_decompressed_bytes:
                    raise PayloadTooLargeError(
                        f"Decompressed NIfTI exceeds limit of {max_decompressed_bytes // (1024**2)} MiB.",
                        code="decompressed_payload_too_large",
                    )
    except PayloadTooLargeError:
        raise
    except Exception as exc:
        raise ValidationError("Uploaded .nii.gz file is corrupt or not a valid gzip stream.", code="corrupt_nifti", detail={"error": str(exc)}) from exc


def inspect_nifti_metadata(path: Path) -> Dict[str, Any]:
    """Read header metadata safely without exposing personal patient filenames."""
    try:
        nii = nib.load(str(path))
        shape = [int(s) for s in nii.shape]
        if len(shape) not in (3, 4):
            raise ValidationError(
                f"Expected 3D or 4D NIfTI volume, got {len(shape)}D shape {shape}.",
                code="unsupported_dimensions",
            )
        # Validate slice readability lightly
        _ = nii.dataobj.dtype
        zooms_raw = nii.header.get_zooms()
        zooms = [round(float(z), 4) for z in zooms_raw[: len(shape)]]
        axcodes = [str(c) for c in nib.orientations.aff2axcodes(nii.affine)]
        dtype = str(nii.get_data_dtype())
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError("Failed to parse NIfTI volume header.", code="invalid_nifti", detail={"error": str(exc)}) from exc

    # Canonical slice count (for 3D axial Z = shape[2]; for 4D cardiac short-axis estimate = min(shape[:3]))
    num_frames = int(shape[3]) if len(shape) == 4 else 1
    num_slices = int(min(shape[:3])) if len(shape) == 4 else int(shape[2])
    return {
        "shape": shape,
        "ndim": len(shape),
        "zooms_mm": zooms,
        "orig_axcodes": axcodes,
        "dtype": dtype,
        "num_slices": num_slices,
        "num_frames": num_frames,
        "suggested_mid_slice": num_slices // 2,
    }


def extract_preview_slice(path: Path, slice_index: int, frame_index: int = 0) -> Tuple[np.ndarray, int, int]:
    nii = nib.load(str(path))
    arr = np.asarray(nii.dataobj, dtype=np.float32)
    if arr.ndim == 4:
        fi = max(0, min(frame_index, arr.shape[3] - 1))
        vol = arr[:, :, :, fi]
        orig_ornt = nib.orientations.io_orientation(nii.affine)
        canon_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
        ras = nib.orientations.apply_orientation(vol, nib.orientations.ornt_transform(orig_ornt, canon_ornt))
        sa = int(np.argmin(ras.shape))
        vol_hwz = np.moveaxis(ras, sa, 2) if sa != 2 else ras
    elif arr.ndim == 3:
        fi = 0
        vol_hwz = np.asarray(nib.as_closest_canonical(nii).dataobj, dtype=np.float32)
    else:
        raise ValidationError(f"Unsupported NIfTI ndim={arr.ndim}.", code="unsupported_dimensions")

    num_z = int(vol_hwz.shape[2])
    zi = max(0, min(slice_index, num_z - 1))
    return np.ascontiguousarray(vol_hwz[:, :, zi], dtype=np.float32), zi, fi
