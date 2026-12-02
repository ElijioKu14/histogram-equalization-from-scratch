import numpy as np
import pytest

from conftest import random_images
from histeq import (
    compute_histogram,
    cumulative_histogram,
    equalize,
    equalize_color,
    equalize_rgb_channels,
    match_histogram,
    matching_lut,
    rgb_to_gray,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)


# --------------------------------------------------------------------------
# Color
# --------------------------------------------------------------------------
def test_ycbcr_round_trip_is_lossless_within_one_level(coffee_rgb):
    back = ycbcr_to_rgb(rgb_to_ycbcr(coffee_rgb))
    assert np.abs(back.astype(int) - coffee_rgb.astype(int)).max() <= 1


def test_ycbcr_matches_opencv(cv2, coffee_rgb):
    ours = rgb_to_ycbcr(coffee_rgb)
    ycrcb = cv2.cvtColor(coffee_rgb, cv2.COLOR_RGB2YCrCb).astype(float)
    theirs = ycrcb[..., [0, 2, 1]]  # OpenCV stores Y, Cr, Cb
    assert np.abs(ours - theirs).max() <= 1.0


def test_gray_image_in_rgb_form_gives_the_gray_result(camera_gray):
    rgb = np.stack([camera_gray] * 3, axis=-1)
    out = equalize_color(rgb)
    expected = equalize(camera_gray)
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], expected)


def _hue_shift(a, b):
    """Mean change in chroma direction (Cb, Cr) between two RGB images."""
    ca, cb = rgb_to_ycbcr(a)[..., 1:], rgb_to_ycbcr(b)[..., 1:]
    return np.abs(ca - cb).mean()


def test_luma_equalization_shifts_colors_less_than_per_channel(chelsea_rgb):
    luma = equalize_color(chelsea_rgb)
    naive = equalize_rgb_channels(chelsea_rgb)
    assert _hue_shift(chelsea_rgb, luma) < _hue_shift(chelsea_rgb, naive)


def test_color_rejects_gray_input(camera_gray):
    with pytest.raises(ValueError):
        equalize_color(camera_gray)


# --------------------------------------------------------------------------
# Histogram matching
# --------------------------------------------------------------------------
def test_matching_an_image_to_itself_changes_nothing():
    for img in random_images(seed=21, count=100):
        np.testing.assert_array_equal(match_histogram(img, img), img)


def test_matching_lut_is_monotonic():
    imgs = list(random_images(seed=22, count=40))
    for a, b in zip(imgs, imgs[1:]):
        lut = matching_lut(compute_histogram(a), compute_histogram(b)).astype(int)
        assert np.all(np.diff(lut) >= 0)


def test_matched_histogram_follows_reference(chelsea_rgb, coffee_rgb):
    src, ref = rgb_to_gray(chelsea_rgb), rgb_to_gray(coffee_rgb)
    out = match_histogram(src, ref)

    def norm_cdf(img):
        c = cumulative_histogram(compute_histogram(img))
        return c / c[-1]

    before = np.abs(norm_cdf(src) - norm_cdf(ref)).max()
    after = np.abs(norm_cdf(out) - norm_cdf(ref)).max()
    assert after < before
    assert after < 0.05  # largest CDF gap (Kolmogorov-Smirnov distance)


def test_matching_to_flat_reference_is_close_to_equalization(camera_gray):
    flat = np.arange(256, dtype=np.uint8).repeat(64).reshape(128, 128)
    matched = match_histogram(camera_gray, flat).astype(int)
    equalized = equalize(camera_gray).astype(int)
    assert np.abs(matched - equalized).max() <= 2


@pytest.mark.slow
def test_matching_reference_and_fast_identical(chelsea_rgb, coffee_rgb):
    src = rgb_to_gray(chelsea_rgb)[:60, :80]
    ref = rgb_to_gray(coffee_rgb)
    np.testing.assert_array_equal(
        match_histogram(src, ref, method="reference"), match_histogram(src, ref, method="fast")
    )
