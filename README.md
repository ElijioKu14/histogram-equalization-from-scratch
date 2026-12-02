# Histogram Equalization from Scratch

[![tests](https://github.com/ElijioKu14/histogram-equalization-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/ElijioKu14/histogram-equalization-from-scratch/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.9%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Contrast enhancement written by hand in Python: **global histogram equalization**,
**color-preserving equalization**, **CLAHE** and **histogram matching**.
No library routine that builds a histogram or equalizes an image
(`cv2.equalizeHist`, `cv2.calcHist`, `np.histogram`, `plt.hist`, ...) is used.
NumPy holds the pixels, Pillow reads and writes files, and matplotlib draws the
counts this code computes.

The results are checked against OpenCV in the test suite:
**global equalization and CLAHE match OpenCV pixel for pixel** on the sample
photos and on hundreds of randomly generated images.

![Before and after equalization](docs/images/comparison.png)

## Contents

- [Key results](#key-results)
- [How it works](#how-it-works)
- [Color images](#color-images)
- [CLAHE: adaptive, contrast-limited equalization](#clahe-adaptive-contrast-limited-equalization)
- [Histogram matching](#histogram-matching)
- [Two implementations: readable and fast](#two-implementations-readable-and-fast)
- [Testing](#testing)
- [Limitations and what I'd improve](#limitations-and-what-id-improve)
- [Project structure](#project-structure)
- [Tools used](#tools-used)
- [How to run](#how-to-run)
- [Credits and about](#credits-and-about)

## Key results

Measured on the sample photo `examples/chelsea.png` (converted to gray) and the
test suite in `tests/`:

| What | Result |
|---|---|
| Global equalization vs. `cv2.equalizeHist` | Identical output, pixel for pixel, on the 3 sample photos and 900 generated test images |
| CLAHE vs. `cv2.createCLAHE` | Identical output for all 6 tested clip-limit / tile-grid settings |
| Gray-level range (chelsea) | 4–194 before, 0–255 after |
| Contrast, standard deviation (chelsea) | 32.12 before, 73.66 after |
| Largest gap between the CDF and the ideal straight line (chelsea) | 0.295 before, 0.010 after |
| NumPy version vs. pixel-loop version (512 x 512 image) | 97x faster (0.59 ms vs. 57.3 ms), same output |
| Test suite | 68 tests, run by CI on Python 3.9–3.13 (Linux) and on Windows and macOS |

## How it works

**1. Color to gray.** Each pixel gets the ITU-R BT.601 luma weighting
`Y = 0.299 R + 0.587 G + 0.114 B`. The eye is most sensitive to green and least
to blue, so the channels are not weighted equally.

**2. Histogram.** `h(k)` is the number of pixels with gray level `k`, for
`k = 0 ... 255`.

**3. Cumulative distribution.** `CDF(k) = h(0) + h(1) + ... + h(k)`.

**4. Mapping.** Each gray level `k` is sent to

$$
s_k = \operatorname{round}\left(\frac{\mathrm{CDF}(k) - \mathrm{CDF}_{\min}}{MN - \mathrm{CDF}_{\min}} \times 255\right)
$$

where `MN` is the number of pixels and `CDF_min` is the first non-zero CDF
value. Subtracting `CDF_min` sends the darkest level present to 0, so the output
uses the full 0–255 range. Because the CDF never decreases, the mapping keeps
the brightness order of the pixels: it spreads out crowded gray levels and
squeezes sparse ones.

**5. Look-up table.** There are only 256 gray levels, so the 256 values `s_k`
are computed once and stored in a table. Each pixel then needs one table lookup
instead of evaluating the formula, and pixels with the same gray level always
get the same new value.

After equalization the CDF is almost a straight line, which is what a flat
histogram looks like:

<p align="center"><img src="docs/images/cdf.png" alt="CDF before and after" width="520"></p>

**Why the result histogram looks like a comb.** All pixels at one gray level
must move together to the same new level; they cannot be split. Crowded levels
are pushed apart, leaving empty levels between them (191 levels in use become
128 here), so the histogram is spread out but never perfectly flat.

**Matching OpenCV exactly.** The table is computed in single precision
(float32) with round-half-to-even, like `cv2.equalizeHist`. In double precision,
values that land within rounding error of `.5` sometimes round the other way,
and about 1–2 % of random test images then differ from OpenCV by one gray level.
In float32 the two agree on every test image.

## Color images

Equalizing R, G and B separately gives each channel a different mapping, so the
balance between channels changes and colors shift (here the background turns
blue). The better way is to convert to YCbCr, equalize only the luma channel Y
and convert back: brightness and contrast change, hue and saturation stay.

![Color equalization](docs/images/color.png)

The RGB ↔ YCbCr conversion (full-range BT.601, as used in JPEG) is written out
by hand in [`color.py`](src/histeq/color.py).

## CLAHE: adaptive, contrast-limited equalization

Global equalization uses one mapping for the whole image, so large smooth areas
get stretched too and their noise becomes visible. **CLAHE** (Contrast Limited
Adaptive Histogram Equalization) fixes this:

1. **Tiles.** The image is split into a grid (8 × 8 by default), and each tile
   gets its own equalization table from its own histogram.
2. **Contrast limit.** Each tile's histogram is cut at a clip limit and the
   cut-off pixels are spread evenly over all bins. A tall peak (a flat region)
   would otherwise produce a very steep mapping, which is what amplifies noise.
3. **Bilinear interpolation.** Each pixel is mapped with the tables of the four
   nearest tile centers and the results are blended by distance, so there are no
   visible seams between tiles.

![Global equalization vs CLAHE](docs/images/clahe.png)

The implementation in [`clahe.py`](src/histeq/clahe.py) follows the conventions
of OpenCV's `cv2.createCLAHE` (relative clip limit, `(columns, rows)` tile grid,
mirror padding when the size is not a multiple of the grid) and produces
identical output for every clip limit and tile grid in the tests.

## Histogram matching

Equalization makes the histogram flat. Matching (also called specification) is
the general case: it reshapes an image's histogram to follow any reference
image. Each source level `k` goes to the smallest reference level `j` with
`CDF_ref(j) / N_ref >= CDF_src(k) / N_src`. The comparison is done with
integers, so there is no rounding error.

![Histogram matching](docs/images/matching.png)

## Two implementations: readable and fast

Every function can run in two ways, and both build the look-up table with the
same code, so they give **identical** output (tested):

- `method="reference"` visits every pixel in plain Python loops. It is slow, but
  each step of the algorithm is visible, which is the point of writing it from
  scratch.
- `method="fast"` (default) does the same counting with `np.bincount` and the
  same mapping with NumPy indexing (`lut[gray]`).

Measured on the 512 × 512 sample `camera.png` (`python scripts/benchmark.py`):

| Implementation                               |  Best time | vs. loops |
|----------------------------------------------|-----------:|----------:|
| equalize, method='reference' (pixel loops)   |    57.3 ms |        1x |
| equalize, method='fast' (NumPy)              |     592 µs |       97x |
| clahe (NumPy, 8x8 tiles)                     |     3.7 ms |         - |
| cv2.equalizeHist (C++, for comparison)       |     153 µs |      374x |
| cv2 CLAHE (C++, for comparison)              |     424 µs |         - |

*Python 3.13, NumPy 2.5. Times vary by machine.*

## Testing

```bash
pip install -e ".[dev]"
pytest
```

68 tests cover:

- **Agreement with OpenCV:** `equalizeHist`, `calcHist`, CLAHE and the YCbCr
  conversion, on the sample photos and on hundreds of generated images
  (full-range noise, narrow low-contrast bands, bell-shaped histograms, images
  with only one to five gray levels).
- **Edge cases:** a single gray level, an all-black image, a 1 × 1 image, two
  levels, an already-equalized image, and equalizing twice.
- **Properties:** the mapping never reverses brightness order, the output
  spans 0–255, shape and dtype are kept, and matching an image to itself changes
  nothing.
- **Command line:** every option, plus clean error messages for missing files,
  non-images, folders and invalid settings.

OpenCV is only a test dependency. Without it, the 19 comparison tests are
skipped and the other 49 still run. GitHub Actions runs the suite on Python
3.9–3.13 on Linux, and on Windows and macOS.

## Limitations and what I'd improve

- **The pixel-loop version is slow on purpose.** It exists to show each step.
  The NumPy version is the one to use, and it is still about 4x slower than
  OpenCV's C++ code.
- **8-bit images only.** When the command-line tool loads a 16-bit or
  floating-point image, values above 255 are clipped to 255 rather than
  rescaled, so such images come out mostly white. Rescaling to 0–255 on load,
  or equalizing with 65,536 levels, would fix this.
- **Color results are not perfectly flat in luma.** Converting back from YCbCr
  to RGB clips colors that fall outside the RGB range, so the final luma
  histogram has small bumps at both ends (visible in the color figure).
- **CLAHE runs on gray images only.** Applying it to the luma channel of a
  color image, like `equalize_color` does for global equalization, would be a
  small addition.
- **Matching is the classic CDF method.** Pixels at one gray level always move
  together, so the matched histogram follows the reference closely but not
  exactly. Exact histogram specification (breaking ties by local mean) would
  remove that gap.
- **The OpenCV comparison covers the OpenCV versions tested.** A future OpenCV
  release that changes its rounding could break the pixel-exact tests; CI
  would catch that.

## Project structure

```
histogram-equalization-from-scratch/
├── src/histeq/
│   ├── core.py          # gray conversion, histogram, CDF, look-up table, equalize()
│   ├── color.py         # RGB <-> YCbCr, luma and per-channel equalization
│   ├── clahe.py         # CLAHE
│   ├── matching.py      # histogram matching
│   ├── plotting.py      # comparison figures and CDF plots
│   └── cli.py           # the `histeq` command
├── tests/               # pytest suite
├── examples/            # CC0 sample images (see examples/README.md)
├── scripts/             # benchmark.py, make_readme_figures.py
└── docs/images/         # figures used in this README
```

## Tools used

Python · NumPy · Pillow · matplotlib · pytest · OpenCV (tests only) · GitHub Actions

## How to run

```bash
git clone https://github.com/ElijioKu14/histogram-equalization-from-scratch.git
cd histogram-equalization-from-scratch
pip install -e .

histeq examples/chelsea.png
```

```
Input: examples/chelsea.png  (451x300, color)
Equalized with method 'fast' in 0.001 s
  Before: min=  4  max=194  mean=119.48  std=32.12  levels used=191
  After : min=  0  max=255  mean=128.61  std=73.66  levels used=128
Saved to output/: gray.png, equalized.png, comparison.png, cdf.png
```

All options:

```bash
histeq photo.jpg -o results            # choose the output folder
histeq photo.jpg --color               # color equalization (luma only, plus the naive version)
histeq photo.jpg --clahe --clip-limit 3 --tiles 8 8
histeq photo.jpg --match reference.jpg # histogram matching
histeq photo.jpg --method reference    # run the pixel-loop version
histeq photo.jpg --no-plots            # only the processed images
python -m histeq --help
```

Or use it as a library:

```python
import numpy as np
from PIL import Image
from histeq import rgb_to_gray, equalize, equalize_color, clahe, match_histogram

rgb = np.asarray(Image.open("photo.jpg").convert("RGB"))
gray = rgb_to_gray(rgb)

equalized = equalize(gray)                 # global equalization
enhanced = equalize_color(rgb)             # color image, hues preserved
local = clahe(gray, clip_limit=2.0, tile_grid=(8, 8))
```

## Credits and about

Sample images are from the [scikit-image](https://scikit-image.org) data set and
are CC0 (no copyright restrictions); see [`examples/README.md`](examples/README.md).

The original assignment was to convert a color image to gray, equalize it to the
0–255 range and compare the images and histograms before and after, without
library histogram functions. Color equalization, CLAHE, histogram matching, the
command-line tool and the test suite were added afterwards.

Introduction to Image Processing course project, 2026.

## License

[MIT](LICENSE)
