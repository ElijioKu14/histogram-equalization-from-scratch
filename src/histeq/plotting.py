"""
Figures: images side by side with their histograms, and CDF curves.

Histograms are computed by this package and drawn as bar charts; matplotlib's
own ``plt.hist`` is never used.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

from .core import L, compute_histogram, cumulative_histogram, rgb_to_gray  # noqa: E402

# one colour per role, reused in every figure
INPUT_COLOR = "#3B6FB6"    # blue: the original image
OUTPUT_COLORS = ["#C8553D", "#2A9D8F", "#8E5EA2", "#E09F3E"]  # each processed version

_STYLE = {
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
}


def _luma(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else rgb_to_gray(img)


def _compact(n: float, _pos=None) -> str:
    """Tick formatter: 4000 -> '4k'."""
    if n >= 1000:
        return f"{n / 1000:g}k"
    return f"{n:g}"


def plot_panels(panels, path, suptitle=None, hist_label="Gray level"):
    """Draw images in a row with each one's histogram underneath.

    Parameters
    ----------
    panels : list of ``(title, image)``; the first is treated as the input.
        Color images are shown in color; their histograms are of the luma.
    path : output file
    """
    n = len(panels)
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6.4),
                                 gridspec_kw={"height_ratios": [1.35, 1]})
        axes = np.asarray(axes).reshape(2, n)
        hists = [compute_histogram(_luma(img)) for _, img in panels]
        ymax = max(int(h.max()) for h in hists) * 1.05

        for i, ((title, img), hist) in enumerate(zip(panels, hists)):
            color = INPUT_COLOR if i == 0 else OUTPUT_COLORS[(i - 1) % len(OUTPUT_COLORS)]
            ax_img, ax_h = axes[0, i], axes[1, i]
            if img.ndim == 2:
                ax_img.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                ax_img.imshow(img)
            ax_img.set_title(title)
            ax_img.axis("off")

            ax_h.bar(np.arange(L), hist, width=1.0, color=color)
            ax_h.set_xlim(-3, 258)
            ax_h.set_ylim(0, ymax)
            ax_h.set_xticks([0, 64, 128, 192, 255])
            ax_h.set_xlabel(hist_label)
            ax_h.yaxis.set_major_formatter(FuncFormatter(_compact))
            if i == 0:
                ax_h.set_ylabel("Pixels")
            else:
                ax_h.tick_params(labelleft=False)

        if suptitle:
            fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_cdf(curves, path):
    """Normalized CDFs of several images, with the ideal straight line.

    ``curves`` is a list of ``(label, image)``; the first is the input.
    """
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        ax.plot([0, 255], [0, 1], color="0.15", linestyle=(0, (4, 3)), linewidth=1,
                label="Ideal (perfectly flat histogram)", zorder=5)
        for i, (label, img) in enumerate(curves):
            color = INPUT_COLOR if i == 0 else OUTPUT_COLORS[(i - 1) % len(OUTPUT_COLORS)]
            cdf = cumulative_histogram(compute_histogram(_luma(img)))
            ax.plot(np.arange(L), cdf / cdf[-1], color=color, linewidth=2, label=label)
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 64, 128, 192, 255])
        ax.set_xlabel("Gray level")
        ax.set_ylabel("Fraction of pixels at or below")
        ax.set_title("After equalization the CDF is close to a straight line")
        ax.legend(frameon=False, loc="lower right", fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
