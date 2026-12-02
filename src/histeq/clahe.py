"""
CLAHE: Contrast Limited Adaptive Histogram Equalization, written from scratch.

Global equalization uses one mapping for the whole image, so a large smooth
region (a dark background, a sky) gets stretched along with everything else
and its noise is amplified. CLAHE fixes this in three steps:

1. **Tiles.** Split the image into a grid of tiles (8 x 8 by default) and build
   one equalization mapping per tile from that tile's own histogram, so each
   region is enhanced according to its own content.
2. **Contrast limit.** Before building a tile's mapping, cut every histogram
   bin at a clip limit and spread the cut-off pixels evenly over all bins.
   A tall peak in the histogram (a flat region) would otherwise give a very
   steep mapping, which is what amplifies noise.
3. **Bilinear interpolation.** Mapping each pixel with only its own tile's
   table would leave visible seams at tile borders. Instead every pixel is
   mapped with the tables of the four nearest tile centres, and the four
   results are blended by distance.

The parameters and the arithmetic follow OpenCV's ``cv2.createCLAHE`` so the
two can be compared directly (the test suite does this):

* ``clip_limit`` is relative: a bin is cut at
  ``max(int(clip_limit * tile_pixels / 256), 1)`` pixels. ``clip_limit <= 0``
  turns clipping off (plain adaptive histogram equalization).
* ``tile_grid`` is ``(columns, rows)``, like OpenCV's ``tileGridSize``.
* When the image size is not a multiple of the grid, the image is padded on the
  bottom and right by mirror reflection before the tile histograms are taken.
"""

from __future__ import annotations

import numpy as np

from .core import L, _check_gray


def _tile_lut(tile: np.ndarray, clip: int | None, lut_scale: np.float32) -> np.ndarray:
    """Clipped-histogram equalization table for one tile."""
    hist = np.bincount(tile.ravel(), minlength=L).astype(np.int64)

    if clip is not None:
        excess = int(np.sum(np.maximum(hist - clip, 0)))
        hist = np.minimum(hist, clip)
        # spread the clipped pixels evenly over all bins ...
        hist += excess // L
        # ... and hand out the remainder one pixel at a time, evenly spaced
        residual = excess - (excess // L) * L
        if residual:
            step = max(L // residual, 1)
            for i in range(0, L, step):
                if residual == 0:
                    break
                hist[i] += 1
                residual -= 1

    cdf = np.cumsum(hist)
    lut = np.rint(cdf.astype(np.float32) * lut_scale)
    return np.clip(lut, 0, 255).astype(np.uint8)


def clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid=(8, 8)) -> np.ndarray:
    """Apply CLAHE to an 8-bit grayscale image.

    Parameters
    ----------
    gray : 2-D uint8 array
    clip_limit : contrast limit (OpenCV convention, typical values 1 ~ 4;
        ``<= 0`` disables clipping)
    tile_grid : ``(columns, rows)`` of the tile grid

    Returns
    -------
    uint8 array with the same shape as ``gray``.
    """
    gray = _check_gray(gray)
    try:
        tiles_x, tiles_y = (int(v) for v in tile_grid)
    except (TypeError, ValueError):
        raise ValueError(f"tile_grid must be two integers (columns, rows), got {tile_grid!r}")
    if tiles_x < 1 or tiles_y < 1:
        raise ValueError(f"tile_grid values must be >= 1, got {tile_grid!r}")

    height, width = gray.shape

    # Pad to a whole number of tiles (OpenCV pads both sides by a full remainder
    # whenever either dimension does not divide evenly; we do the same).
    if width % tiles_x == 0 and height % tiles_y == 0:
        src = gray
    else:
        pad_y = tiles_y - height % tiles_y
        pad_x = tiles_x - width % tiles_x
        if pad_y >= height or pad_x >= width:
            raise ValueError(
                f"image of size {width} x {height} is too small for a "
                f"{tiles_x} x {tiles_y} tile grid"
            )
        src = np.pad(gray, ((0, pad_y), (0, pad_x)), mode="reflect")

    tile_h = src.shape[0] // tiles_y
    tile_w = src.shape[1] // tiles_x
    tile_pixels = tile_h * tile_w

    clip = None
    if clip_limit > 0:
        clip = max(int(clip_limit * tile_pixels / L), 1)
    lut_scale = np.float32(L - 1) / np.float32(tile_pixels)

    # one look-up table per tile: luts[ty, tx, level]
    luts = np.empty((tiles_y, tiles_x, L), dtype=np.uint8)
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            tile = src[ty * tile_h:(ty + 1) * tile_h, tx * tile_w:(tx + 1) * tile_w]
            luts[ty, tx] = _tile_lut(tile, clip, lut_scale)

    # Bilinear interpolation between the four nearest tile centres.
    # Position of each pixel measured in tiles, relative to tile centres.
    xf = np.arange(width, dtype=np.float32) * (np.float32(1) / np.float32(tile_w)) - np.float32(0.5)
    yf = np.arange(height, dtype=np.float32) * (np.float32(1) / np.float32(tile_h)) - np.float32(0.5)
    x1 = np.floor(xf).astype(np.int64)
    y1 = np.floor(yf).astype(np.int64)
    xa = (xf - x1).astype(np.float32)          # weight of the right-hand tile
    ya = (yf - y1).astype(np.float32)          # weight of the lower tile
    x2 = np.minimum(x1 + 1, tiles_x - 1)
    y2 = np.minimum(y1 + 1, tiles_y - 1)
    x1 = np.maximum(x1, 0)
    y1 = np.maximum(y1, 0)

    lutf = luts.astype(np.float32)
    Y1, X1 = y1[:, None], x1[None, :]
    Y2, X2 = y2[:, None], x2[None, :]
    v = gray

    top = lutf[Y1, X1, v] * (1 - xa)[None, :] + lutf[Y1, X2, v] * xa[None, :]
    bottom = lutf[Y2, X1, v] * (1 - xa)[None, :] + lutf[Y2, X2, v] * xa[None, :]
    out = top * (1 - ya)[:, None] + bottom * ya[:, None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
