import numpy as np
import pytest

from conftest import random_images
from histeq import (
    compute_histogram,
    cumulative_histogram,
    equalization_lut,
    equalize,
    rgb_to_gray,
)



# --------------------------------------------------------------------------
# Agreement with OpenCV
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_opencv_equalizehist_on_random_images(cv2, seed):
    for img in random_images(seed=seed, count=300):
        np.testing.assert_array_equal(equalize(img), cv2.equalizeHist(img))


def test_matches_opencv_on_sample_photos(cv2, chelsea_rgb, coffee_rgb, camera_gray):
    for gray in (rgb_to_gray(chelsea_rgb), rgb_to_gray(coffee_rgb), camera_gray):
        np.testing.assert_array_equal(equalize(gray), cv2.equalizeHist(gray))


def test_histogram_matches_opencv_calchist(cv2, camera_gray):
    expected = cv2.calcHist([camera_gray], [0], None, [256], [0, 256]).ravel()
    np.testing.assert_array_equal(compute_histogram(camera_gray), expected.astype(np.int64))


def test_gray_conversion_within_one_level_of_opencv(cv2, coffee_rgb):
    # OpenCV uses fixed-point weights, so a few pixels may round the other way
    ours = rgb_to_gray(coffee_rgb).astype(int)
    theirs = cv2.cvtColor(coffee_rgb, cv2.COLOR_RGB2GRAY).astype(int)
    assert np.abs(ours - theirs).max() <= 1


# --------------------------------------------------------------------------
# Reference (pixel loop) and fast (NumPy) implementations agree
# --------------------------------------------------------------------------
@pytest.mark.slow
def test_reference_and_fast_are_identical(chelsea_rgb):
    gray = rgb_to_gray(chelsea_rgb)[:120, :160]  # keep the loop version quick
    ref, hist_ref, lut_ref = equalize(gray, method="reference", return_details=True)
    fast, hist_fast, lut_fast = equalize(gray, method="fast", return_details=True)
    np.testing.assert_array_equal(hist_ref, hist_fast)
    np.testing.assert_array_equal(lut_ref, lut_fast)
    np.testing.assert_array_equal(ref, fast)


@pytest.mark.slow
def test_reference_and_fast_identical_on_random_images():
    for img in random_images(seed=7, count=40, max_side=30):
        np.testing.assert_array_equal(equalize(img, "reference"), equalize(img, "fast"))


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------
@pytest.mark.parametrize("value", [0, 1, 128, 254, 255])
def test_single_gray_level_is_left_unchanged(value):
    img = np.full((10, 12), value, dtype=np.uint8)
    np.testing.assert_array_equal(equalize(img), img)


def test_all_black_image():
    img = np.zeros((5, 5), dtype=np.uint8)
    np.testing.assert_array_equal(equalize(img), img)


def test_two_levels_become_black_and_white():
    img = np.array([[100, 100, 150, 150]], dtype=np.uint8)
    np.testing.assert_array_equal(equalize(img), [[0, 0, 255, 255]])


def test_single_pixel_image():
    img = np.array([[77]], dtype=np.uint8)
    np.testing.assert_array_equal(equalize(img), img)


def test_already_equalized_image_is_unchanged():
    # every level used exactly once: the histogram is already flat
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    np.testing.assert_array_equal(equalize(img), img)


def test_equalizing_twice_changes_nothing_more(camera_gray):
    once = equalize(camera_gray)
    np.testing.assert_array_equal(equalize(once), once)


# --------------------------------------------------------------------------
# Properties that must always hold
# --------------------------------------------------------------------------
def test_shape_and_dtype_preserved():
    for img in random_images(seed=3, count=50):
        out = equalize(img)
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_lut_is_monotonic_so_brightness_order_is_kept():
    for img in random_images(seed=4, count=100):
        lut = equalization_lut(compute_histogram(img)).astype(int)
        assert np.all(np.diff(lut) >= 0)


def test_output_spans_full_range_when_two_or_more_levels():
    for img in random_images(seed=5, count=100):
        if len(np.unique(img)) < 2:
            continue
        out = equalize(img)
        assert out.min() == 0 and out.max() == 255


def test_histogram_counts_every_pixel():
    for img in random_images(seed=6, count=50):
        hist = compute_histogram(img)
        assert hist.shape == (256,)
        assert hist.sum() == img.size


def test_cumulative_histogram():
    np.testing.assert_array_equal(cumulative_histogram([1, 0, 2, 3]), [1, 1, 3, 6])


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
def test_rejects_empty_image():
    with pytest.raises(ValueError, match="empty"):
        equalize(np.zeros((0, 5), dtype=np.uint8))


def test_rejects_wrong_dtype():
    with pytest.raises(TypeError, match="uint8"):
        equalize(np.zeros((4, 4), dtype=np.float32))


def test_rejects_color_image():
    with pytest.raises(ValueError, match="2-D"):
        equalize(np.zeros((4, 4, 3), dtype=np.uint8))


def test_rejects_unknown_method():
    with pytest.raises(ValueError, match="method"):
        equalize(np.zeros((4, 4), dtype=np.uint8), method="magic")


def test_rgb_to_gray_passes_gray_through(camera_gray):
    np.testing.assert_array_equal(rgb_to_gray(camera_gray), camera_gray)


def test_rgb_to_gray_drops_alpha_channel():
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[..., :3] = 200
    rgba[..., 3] = 0
    np.testing.assert_array_equal(rgb_to_gray(rgba), np.full((2, 2), 200))
