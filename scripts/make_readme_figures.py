"""
Regenerate the figures shown in README.md (saved to docs/images/).

    python scripts/make_readme_figures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from histeq import clahe, equalize, equalize_color, equalize_rgb_channels, match_histogram, rgb_to_gray
from histeq.plotting import plot_cdf, plot_panels

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"


def load(name):
    return np.asarray(Image.open(ROOT / "examples" / name).convert("RGB"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cat = load("chelsea.png")
    coffee = load("coffee.png")
    gray = rgb_to_gray(cat)
    eq = equalize(gray)

    plot_panels([("Original (gray)", gray), ("Equalized", eq)], OUT / "comparison.png")
    plot_cdf([("Before", gray), ("After", eq)], OUT / "cdf.png")
    plot_panels(
        [("Original", cat),
         ("Per-channel RGB (naive)", equalize_rgb_channels(cat)),
         ("Luma only (Y of YCbCr)", equalize_color(cat))],
        OUT / "color.png", hist_label="Luma level",
    )
    plot_panels(
        [("Original (gray)", gray), ("Global equalization", eq),
         ("CLAHE (clip 2, 8x8 tiles)", clahe(gray, 2.0, (8, 8)))],
        OUT / "clahe.png",
    )
    ref = rgb_to_gray(coffee)
    plot_panels(
        [("Source", gray), ("Reference", ref), ("Source matched to reference", match_histogram(gray, ref))],
        OUT / "matching.png",
    )
    for p in sorted(OUT.glob("*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
