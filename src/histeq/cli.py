"""
Command-line interface.

    histeq examples/chelsea.png
    histeq photo.jpg -o results --color --clahe --match examples/coffee.png
    python -m histeq --help
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .clahe import clahe
from .color import equalize_color, equalize_rgb_channels
from .core import equalize, image_stats, rgb_to_gray
from .matching import match_histogram


class CLIError(Exception):
    """An error that is reported to the user as a one-line message."""


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file as an RGB (H x W x 3) or gray (H x W) uint8 array."""
    from PIL import Image, UnidentifiedImageError

    path = Path(path)
    if not path.exists():
        raise CLIError(f"input file not found: {path}")
    if path.is_dir():
        raise CLIError(f"input is a folder, not an image file: {path}")
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode in ("L", "1", "I;16", "I", "F"):
                arr = np.asarray(im.convert("L"))
            else:
                arr = np.asarray(im.convert("RGB"))
    except UnidentifiedImageError:
        raise CLIError(f"not a readable image file: {path}")
    except OSError as exc:
        raise CLIError(f"could not read {path}: {exc}")
    if arr.size == 0:
        raise CLIError(f"image has no pixels: {path}")
    return arr


def save_image(arr: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(arr).save(path)


def _format_stats(img: np.ndarray) -> str:
    s = image_stats(img)
    return (f"min={s['min']:3d}  max={s['max']:3d}  mean={s['mean']:6.2f}  "
            f"std={s['std']:5.2f}  levels used={s['levels_used']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="histeq",
        description="Histogram equalization written from scratch: global, "
                    "color-preserving, CLAHE and histogram matching.",
    )
    p.add_argument("input", help="input image (any format Pillow can read)")
    p.add_argument("-o", "--output-dir", default="output",
                   help="folder for the results (default: ./output)")
    p.add_argument("--method", choices=["fast", "reference"], default="fast",
                   help="'fast' uses NumPy; 'reference' uses plain pixel loops "
                        "(slow, but shows every step). Results are identical.")
    p.add_argument("--color", action="store_true",
                   help="also equalize the color image (luma only, and the naive "
                        "per-channel version for comparison)")
    p.add_argument("--clahe", action="store_true",
                   help="also apply CLAHE (adaptive, contrast-limited)")
    p.add_argument("--clip-limit", type=float, default=2.0,
                   help="CLAHE contrast limit, OpenCV convention (default 2.0; 0 = no limit)")
    p.add_argument("--tiles", type=int, nargs=2, default=(8, 8), metavar=("COLS", "ROWS"),
                   help="CLAHE tile grid (default 8 8)")
    p.add_argument("--match", metavar="REFERENCE",
                   help="also match the histogram to this reference image")
    p.add_argument("--no-plots", action="store_true",
                   help="save only the processed images, no figures")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def run(args: argparse.Namespace) -> int:
    if args.clip_limit < 0:
        raise CLIError("--clip-limit must be 0 or greater")
    if min(args.tiles) < 1:
        raise CLIError("--tiles values must be 1 or greater")

    img = load_image(args.input)
    is_color = img.ndim == 3
    if args.color and not is_color:
        print("note: --color ignored, the input is already grayscale", file=sys.stderr)

    out_dir = Path(args.output_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CLIError(f"cannot create output folder {out_dir}: {exc}")

    h, w = img.shape[:2]
    print(f"Input: {args.input}  ({w}x{h}, {'color' if is_color else 'grayscale'})")
    gray = rgb_to_gray(img)

    t0 = time.perf_counter()
    eq = equalize(gray, method=args.method)
    print(f"Equalized with method '{args.method}' in {time.perf_counter() - t0:.3f} s")
    print("  Before:", _format_stats(gray))
    print("  After :", _format_stats(eq))

    saved = ["gray.png", "equalized.png"]
    save_image(gray, out_dir / "gray.png")
    save_image(eq, out_dir / "equalized.png")

    extra_panels = []
    if args.clahe:
        try:
            c = clahe(gray, clip_limit=args.clip_limit, tile_grid=tuple(args.tiles))
        except ValueError as exc:
            raise CLIError(str(exc))
        save_image(c, out_dir / "clahe.png")
        saved.append("clahe.png")
        print("  CLAHE :", _format_stats(c))
        extra_panels.append((f"CLAHE (clip {args.clip_limit:g})", c))

    if args.match:
        ref = rgb_to_gray(load_image(args.match))
        m = match_histogram(gray, ref, method=args.method)
        save_image(m, out_dir / "matched.png")
        saved.append("matched.png")
        print("  Match :", _format_stats(m))

    color_eq = color_naive = None
    if args.color and is_color:
        color_eq = equalize_color(img, method=args.method)
        color_naive = equalize_rgb_channels(img, method=args.method)
        save_image(color_eq, out_dir / "color_equalized.png")
        save_image(color_naive, out_dir / "color_per_channel.png")
        saved += ["color_equalized.png", "color_per_channel.png"]

    if not args.no_plots:
        from .plotting import plot_cdf, plot_panels

        plot_panels([("Original (gray)", gray), ("Equalized", eq)],
                    out_dir / "comparison.png")
        plot_cdf([("Before", gray), ("After", eq)], out_dir / "cdf.png")
        saved += ["comparison.png", "cdf.png"]
        if extra_panels:
            plot_panels([("Original (gray)", gray), ("Global equalization", eq)]
                        + extra_panels, out_dir / "clahe_comparison.png")
            saved.append("clahe_comparison.png")
        if args.match:
            plot_panels([("Original (gray)", gray), ("Reference", ref), ("Matched", m)],
                        out_dir / "matching_comparison.png")
            saved.append("matching_comparison.png")
        if color_eq is not None:
            plot_panels([("Original", img), ("Per-channel RGB (naive)", color_naive),
                         ("Luma only (Y of YCbCr)", color_eq)],
                        out_dir / "color_comparison.png", hist_label="Luma level")
            saved.append("color_comparison.png")

    print(f"Saved to {out_dir}/: " + ", ".join(saved))
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
