"""
Time the pixel-loop reference implementation against the NumPy version
(and OpenCV, if it is installed) on a 512 x 512 image.

    python scripts/benchmark.py
"""

from __future__ import annotations

import platform
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from histeq import clahe, equalize

ROOT = Path(__file__).resolve().parent.parent


def best_of(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times), statistics.median(times)


def fmt(seconds):
    return f"{seconds * 1000:,.1f} ms" if seconds >= 1e-3 else f"{seconds * 1e6:,.0f} µs"


def main():
    gray = np.asarray(Image.open(ROOT / "examples" / "camera.png"))
    print(f"Image: camera.png {gray.shape[1]}x{gray.shape[0]} "
          f"({gray.size:,} pixels), Python {platform.python_version()}, "
          f"NumPy {np.__version__}\n")

    rows = [
        ("equalize, method='reference' (pixel loops)", lambda: equalize(gray, "reference"), 3),
        ("equalize, method='fast' (NumPy)", lambda: equalize(gray, "fast"), 200),
        ("clahe (NumPy, 8x8 tiles)", lambda: clahe(gray), 50),
    ]
    try:
        import cv2
        rows.append(("cv2.equalizeHist (C++, for comparison)", lambda: cv2.equalizeHist(gray), 500))
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        rows.append(("cv2 CLAHE (C++, for comparison)", lambda: cl.apply(gray), 500))
    except ImportError:
        print("(OpenCV not installed: skipping the OpenCV rows)\n")

    ref_time = None
    print(f"| {'Implementation':<44} | {'Best time':>10} | {'vs. loops':>9} |")
    print(f"|{'-' * 46}|{'-' * 11}:|{'-' * 10}:|")
    for name, fn, repeats in rows:
        best, _ = best_of(fn, repeats)
        if ref_time is None:
            ref_time = best
        # a speed-up only means something between implementations of the same thing
        if "clahe" in name.lower():
            speedup = "-"
        else:
            speedup = "1x" if best == ref_time else f"{ref_time / best:,.0f}x"
        print(f"| {name:<44} | {fmt(best):>10} | {speedup:>9} |")


if __name__ == "__main__":
    main()
