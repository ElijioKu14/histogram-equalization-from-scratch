"""
Histogram equalization for color images.

The right way: convert RGB to YCbCr, equalize only the luma channel Y, and
convert back. Brightness and contrast change; the chroma channels Cb and Cr,
which carry the hue and saturation, are left alone, so colors do not shift.

The naive way (shown for comparison): equalize R, G and B separately. Each
channel gets its own, different mapping, so the ratio between the channels
changes and colors shift, often toward gray or with a color cast.

The color-space conversion is the full-range ITU-R BT.601 (JPEG) YCbCr,
written out by hand.
"""

from __future__ import annotations

import numpy as np

from .core import equalize


def _check_rgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an H x W x 3 RGB image, got shape {rgb.shape}")
    if rgb.size == 0:
        raise ValueError("the image is empty (0 pixels)")
    if rgb.dtype != np.uint8:
        raise TypeError(f"expected an 8-bit image (dtype uint8), got dtype {rgb.dtype}")
    return rgb


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """RGB (uint8) to full-range BT.601 YCbCr as float64, channels Y, Cb, Cr."""
    rgb = _check_rgb(rgb).astype(np.float64)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128.0 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128.0 + 0.5 * R - 0.418688 * G - 0.081312 * B
    return np.stack([Y, Cb, Cr], axis=-1)


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """Full-range BT.601 YCbCr (float) back to RGB uint8, rounded and clipped."""
    ycbcr = np.asarray(ycbcr, dtype=np.float64)
    Y, Cb, Cr = ycbcr[..., 0], ycbcr[..., 1] - 128.0, ycbcr[..., 2] - 128.0
    R = Y + 1.402 * Cr
    G = Y - 0.344136 * Cb - 0.714136 * Cr
    B = Y + 1.772 * Cb
    rgb = np.stack([R, G, B], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def equalize_color(rgb: np.ndarray, method: str = "fast") -> np.ndarray:
    """Equalize a color image on its luma channel only (colors are preserved)."""
    ycbcr = rgb_to_ycbcr(rgb)
    y = np.clip(np.round(ycbcr[..., 0]), 0, 255).astype(np.uint8)
    ycbcr[..., 0] = equalize(y, method=method)
    return ycbcr_to_rgb(ycbcr)


def equalize_rgb_channels(rgb: np.ndarray, method: str = "fast") -> np.ndarray:
    """Naive version: equalize R, G and B independently (colors shift)."""
    rgb = _check_rgb(rgb)
    return np.stack([equalize(np.ascontiguousarray(rgb[..., c]), method=method)
                     for c in range(3)], axis=-1)
