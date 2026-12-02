"""Histogram equalization written from scratch (global, color, CLAHE, matching)."""

__version__ = "1.0.0"

from .clahe import clahe
from .color import equalize_color, equalize_rgb_channels, rgb_to_ycbcr, ycbcr_to_rgb
from .core import (
    apply_lut,
    compute_histogram,
    cumulative_histogram,
    equalization_lut,
    equalize,
    image_stats,
    rgb_to_gray,
)
from .matching import match_histogram, matching_lut

__all__ = [
    "apply_lut",
    "clahe",
    "compute_histogram",
    "cumulative_histogram",
    "equalization_lut",
    "equalize",
    "equalize_color",
    "equalize_rgb_channels",
    "image_stats",
    "match_histogram",
    "matching_lut",
    "rgb_to_gray",
    "rgb_to_ycbcr",
    "ycbcr_to_rgb",
]
