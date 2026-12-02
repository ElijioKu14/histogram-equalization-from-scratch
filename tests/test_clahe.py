import numpy as np
import pytest

from conftest import random_images
from histeq import clahe, rgb_to_gray


PARAMS = [
    (2.0, (8, 8)),
    (4.0, (4, 4)),
    (1.0, (3, 5)),      # tile grid that does not divide the image evenly
    (40.0, (8, 8)),     # OpenCV's default clip limit
    (0.0, (8, 8)),      # no clipping: plain adaptive equalization
    (2.0, (1, 1)),      # a single tile
]


@pytest.mark.parametrize("clip_limit,tile_grid", PARAMS)
def test_matches_opencv_on_sample_photos(cv2, chelsea_rgb, coffee_rgb, camera_gray, clip_limit, tile_grid):
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    for gray in (rgb_to_gray(chelsea_rgb), rgb_to_gray(coffee_rgb), camera_gray):
        np.testing.assert_array_equal(clahe(gray, clip_limit, tile_grid), cl.apply(gray))


@pytest.mark.parametrize("clip_limit,tile_grid", PARAMS)
def test_matches_opencv_on_random_images(cv2, clip_limit, tile_grid):
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    for img in random_images(seed=11, count=60, max_side=120):
        if img.shape[0] < 2 * tile_grid[1] or img.shape[1] < 2 * tile_grid[0]:
            continue  # too small for this grid
        np.testing.assert_array_equal(clahe(img, clip_limit, tile_grid), cl.apply(img))


def test_shape_and_dtype_preserved(camera_gray):
    out = clahe(camera_gray)
    assert out.shape == camera_gray.shape and out.dtype == np.uint8


def test_flat_image_stays_flat():
    img = np.full((64, 64), 90, dtype=np.uint8)
    out = clahe(img)
    assert len(np.unique(out)) == 1


def test_lower_clip_limit_means_less_contrast_change(camera_gray):
    gentle = clahe(camera_gray, clip_limit=1.0).astype(int)
    strong = clahe(camera_gray, clip_limit=8.0).astype(int)
    base = camera_gray.astype(int)
    assert np.abs(gentle - base).mean() < np.abs(strong - base).mean()


@pytest.mark.parametrize("grid", [(0, 8), (8, -1), ("a", 2), (8,)])
def test_rejects_bad_tile_grid(camera_gray, grid):
    with pytest.raises(ValueError):
        clahe(camera_gray, tile_grid=grid)


def test_rejects_image_too_small_for_grid():
    with pytest.raises(ValueError, match="too small"):
        # padding 2 px up to 8 would need a 6 px mirror of a 2 px image
        clahe(np.zeros((2, 2), dtype=np.uint8), tile_grid=(8, 8))
