"""
Histogram matching (also called histogram specification).

Equalization makes the output histogram as flat as possible. Matching is the
general case: it makes the output histogram follow the histogram of any
reference image. For each source gray level ``k`` we take the smallest
reference level ``j`` whose cumulative fraction of pixels reaches the source's:

    map(k) = min { j : CDF_ref(j) / N_ref >= CDF_src(k) / N_src }

The comparison is done with integers (cross-multiplied) so that there is no
floating-point rounding at all. Matching to a perfectly flat reference
histogram is the same idea as equalization.
"""

from __future__ import annotations

import numpy as np

from .core import L, _check_gray, apply_lut, compute_histogram, cumulative_histogram


def matching_lut(source_hist, reference_hist) -> np.ndarray:
    """256-entry table that maps source gray levels onto the reference's."""
    src_cdf = cumulative_histogram(source_hist)
    ref_cdf = cumulative_histogram(reference_hist)
    n_src, n_ref = int(src_cdf[-1]), int(ref_cdf[-1])
    if n_src == 0 or n_ref == 0:
        raise ValueError("histograms must not be empty")

    lut = np.zeros(L, dtype=np.uint8)
    j = 0
    for k in range(L):
        # CDF_ref(j)/n_ref >= CDF_src(k)/n_src  <=>  CDF_ref(j)*n_src >= CDF_src(k)*n_ref
        # both CDFs only increase, so j never has to move backwards
        while j < L - 1 and int(ref_cdf[j]) * n_src < int(src_cdf[k]) * n_ref:
            j += 1
        lut[k] = j
    return lut


def match_histogram(gray: np.ndarray, reference: np.ndarray, method: str = "fast") -> np.ndarray:
    """Remap ``gray`` so that its histogram follows ``reference``'s.

    Both images must be 8-bit grayscale; they do not need the same size.
    """
    gray = _check_gray(gray)
    reference = _check_gray(reference)
    lut = matching_lut(compute_histogram(gray, method), compute_histogram(reference, method))
    return apply_lut(gray, lut, method)
