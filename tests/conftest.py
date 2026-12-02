from pathlib import Path

import numpy as np
import pytest
from PIL import Image

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load_example(name: str) -> np.ndarray:
    with Image.open(EXAMPLES / name) as im:
        return np.asarray(im.convert("RGB") if im.mode != "L" else im)


@pytest.fixture(scope="session")
def chelsea_rgb():
    return load_example("chelsea.png")


@pytest.fixture(scope="session")
def coffee_rgb():
    return load_example("coffee.png")


@pytest.fixture(scope="session")
def camera_gray():
    return load_example("camera.png")


def random_images(seed=0, count=200, max_side=80):
    """Gray images of many shapes and histogram shapes, including awkward ones."""
    rng = np.random.default_rng(seed)
    for i in range(count):
        h, w = (int(v) for v in rng.integers(1, max_side, 2))
        kind = i % 4
        if kind == 0:      # uniform noise over the full range
            img = rng.integers(0, 256, (h, w))
        elif kind == 1:    # narrow band of levels (low contrast)
            lo = int(rng.integers(0, 230))
            img = rng.integers(lo, lo + 25, (h, w))
        elif kind == 2:    # bell-shaped histogram
            img = rng.normal(int(rng.integers(30, 220)), rng.uniform(1, 40), (h, w))
        else:              # only a few distinct levels
            levels = rng.choice(256, size=int(rng.integers(1, 6)), replace=False)
            img = rng.choice(levels, size=(h, w))
        yield np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def cv2():
    """OpenCV, used only as a reference to compare against; skip if missing."""
    return pytest.importorskip("cv2")
