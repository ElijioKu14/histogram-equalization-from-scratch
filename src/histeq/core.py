"""
Grayscale conversion and global histogram equalization, written from scratch.

Two implementations share one look-up-table builder:

* ``method="reference"`` visits every pixel in plain Python loops. It is slow,
  but every step of the algorithm is visible, which is the point of this
  project.
* ``method="fast"`` does the same counting and mapping with NumPy
  (``np.bincount`` and fancy indexing). Because both methods build the look-up
  table with the same function, they produce identical output.

No library routine that computes a histogram or performs equalization
(``cv2.calcHist``, ``cv2.equalizeHist``, ``np.histogram``, ...) is used.
"""

from __future__ import annotations

import numpy as np

L = 256  # number of gray levels in an 8-bit image (0 ~ 255)

METHODS = ("reference", "fast")


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def _check_gray(gray: np.ndarray) -> np.ndarray:
    """Make sure ``gray`` is a non-empty 2-D uint8 array."""
    gray = np.asarray(gray)
    if gray.ndim != 2:
        raise ValueError(
            f"expected a 2-D grayscale image, got an array with shape {gray.shape}"
        )
    if gray.size == 0:
        raise ValueError("the image is empty (0 pixels)")
    if gray.dtype != np.uint8:
        raise TypeError(
            f"expected an 8-bit image (dtype uint8), got dtype {gray.dtype}"
        )
    return gray


def _check_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")


# ---------------------------------------------------------------------------
# 1. Color to grayscale
# ---------------------------------------------------------------------------
def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image with the ITU-R BT.601 luma weights.

    ``Y = 0.299 R + 0.587 G + 0.114 B``, rounded and clipped to 0 ~ 255.
    A 2-D (already gray) uint8 image is returned unchanged.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        return _check_gray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"expected an H x W x 3 RGB image, got shape {rgb.shape}")
    if rgb.size == 0:
        raise ValueError("the image is empty (0 pixels)")
    rgb = rgb[:, :, :3].astype(np.float64)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Histogram
# ---------------------------------------------------------------------------
def compute_histogram(gray: np.ndarray, method: str = "fast") -> np.ndarray:
    """Count how many pixels hold each gray level 0 ~ 255.

    Returns an int64 array of length 256.
    """
    gray = _check_gray(gray)
    _check_method(method)

    if method == "fast":
        return np.bincount(gray.ravel(), minlength=L).astype(np.int64)

    # reference: visit every pixel
    hist = [0] * L
    height, width = gray.shape
    for y in range(height):
        for x in range(width):
            hist[gray[y, x]] += 1
    return np.array(hist, dtype=np.int64)


def cumulative_histogram(hist) -> np.ndarray:
    """Running sum of a histogram: ``cdf(k) = hist(0) + ... + hist(k)``."""
    cdf = [0] * len(hist)
    running = 0
    for k, h in enumerate(hist):
        running += int(h)
        cdf[k] = running
    return np.array(cdf, dtype=np.int64)


# ---------------------------------------------------------------------------
# 3. Look-up table and mapping
# ---------------------------------------------------------------------------
def equalization_lut(hist) -> np.ndarray:
    """Build the 256-entry equalization look-up table from a histogram.

    Discrete equalization formula::

        s_k = round( (cdf(k) - cdf_min) / (M*N - cdf_min) * (L - 1) )

    where ``cdf_min`` is the first non-zero CDF value and ``M*N`` the pixel
    count. Subtracting ``cdf_min`` sends the darkest level present to 0, so the
    output spans the full 0 ~ 255 range. An image with a single gray level is
    left unchanged (identity table), the same behaviour as OpenCV.
    """
    hist = np.asarray(hist)
    if hist.shape != (L,):
        raise ValueError(f"histogram must have {L} bins, got shape {hist.shape}")
    cdf = cumulative_histogram(hist)
    total = int(cdf[-1])
    if total == 0:
        raise ValueError("the histogram is empty (0 pixels)")

    cdf_min = next(int(c) for c in cdf if c > 0)
    if total == cdf_min:  # every pixel has the same gray level
        return np.arange(L, dtype=np.uint8)

    # The arithmetic is done in single precision (float32) with
    # round-half-to-even, the same as OpenCV's cv2.equalizeHist. In double
    # precision, a value that lands within rounding error of .5 can round the
    # other way, so about 1-2 % of random test images would differ by one gray
    # level from OpenCV; in float32 they match pixel for pixel.
    scale = np.float32(L - 1) / np.float32(total - cdf_min)
    lut = [0] * L
    for k in range(L):
        if cdf[k] < cdf_min:  # unused levels darker than the darkest pixel
            lut[k] = 0
        else:
            s = np.float32(cdf[k] - cdf_min) * scale
            lut[k] = int(np.rint(s))
    return np.array(lut, dtype=np.uint8)


def apply_lut(gray: np.ndarray, lut, method: str = "fast") -> np.ndarray:
    """Replace every pixel's gray level ``k`` with ``lut[k]``."""
    gray = _check_gray(gray)
    _check_method(method)
    lut = np.asarray(lut, dtype=np.uint8)
    if lut.shape != (L,):
        raise ValueError(f"look-up table must have {L} entries, got shape {lut.shape}")

    if method == "fast":
        return lut[gray]

    out = np.zeros_like(gray)
    height, width = gray.shape
    for y in range(height):
        for x in range(width):
            out[y, x] = lut[gray[y, x]]
    return out


def equalize(gray: np.ndarray, method: str = "fast", return_details: bool = False):
    """Histogram-equalize an 8-bit grayscale image.

    Parameters
    ----------
    gray : 2-D uint8 array
    method : ``"fast"`` (NumPy, default) or ``"reference"`` (pixel loops)
    return_details : if True, return ``(equalized, histogram, lut)``

    Returns
    -------
    The equalized image (same shape, uint8), or a tuple if ``return_details``.
    """
    gray = _check_gray(gray)
    hist = compute_histogram(gray, method)
    lut = equalization_lut(hist)
    equalized = apply_lut(gray, lut, method)
    if return_details:
        return equalized, hist, lut
    return equalized


def image_stats(img: np.ndarray) -> dict:
    """Simple contrast statistics used in the CLI summary and the README."""
    img = np.asarray(img)
    gray = img if img.ndim == 2 else rgb_to_gray(img)
    hist = np.bincount(gray.ravel(), minlength=L)
    return {
        "min": int(gray.min()),
        "max": int(gray.max()),
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "levels_used": int(np.count_nonzero(hist)),
    }
