"""PNG slice and segmentation overlay rendering helpers."""

from __future__ import annotations

import base64
import io
from typing import Dict, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw


def normalize_to_u8_display(img_hw: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_hw, dtype=np.float32)
    nz = arr[arr > 0]
    ref = nz if nz.size >= 16 else arr.ravel()
    lo, hi = np.percentile(ref, (1.0, 99.0)) if ref.size else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def render_grayscale_png_bytes(img_hw: np.ndarray) -> bytes:
    u8 = normalize_to_u8_display(img_hw)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def render_overlay_png_bytes(
    img_hw: np.ndarray,
    masks_by_label: Dict[int, np.ndarray],
    colors_rgba: Dict[int, tuple[int, int, int, float]],
    boxes_xyxy: Optional[Sequence[Optional[Sequence[float]]]] = None,
) -> bytes:
    u8 = normalize_to_u8_display(img_hw)
    rgb = np.stack([u8, u8, u8], axis=-1).astype(np.float32)
    for label_id, mask in masks_by_label.items():
        if label_id not in colors_rgba:
            continue
        m = np.asarray(mask) > 0
        if not np.any(m):
            continue
        r, g, b, alpha = colors_rgba[label_id]
        rgb[m, 0] = (1.0 - alpha) * rgb[m, 0] + alpha * r
        rgb[m, 1] = (1.0 - alpha) * rgb[m, 1] + alpha * g
        rgb[m, 2] = (1.0 - alpha) * rgb[m, 2] + alpha * b

    pil = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    if boxes_xyxy:
        draw = ImageDraw.Draw(pil)
        for bx in boxes_xyxy:
            if bx is None or len(bx) != 4:
                continue
            draw.rectangle([float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])], outline=(255, 220, 0), width=1)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def bytes_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


CARDIAC_COLORS_RGBA = {
    1: (50, 155, 255, 0.42),  # LV - blue
    2: (50, 240, 90, 0.48),   # MYO - green
    3: (255, 80, 80, 0.42),   # RV - red
}

PROSTATE_COLORS_RGBA = {
    1: (40, 220, 180, 0.45),  # whole_gland - teal
}
