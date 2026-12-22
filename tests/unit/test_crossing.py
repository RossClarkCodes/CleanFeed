"""Stick tape needs a path to the kickplate, even on a changing ad."""
import cv2
import numpy as np
import pytest

from cleanfeed.crossing import protect_crossings


@pytest.mark.parametrize("flipped", [False, True])
def test_diagonal_tape_over_colour_is_protected_without_filling_letters(flipped):
    strip = np.full((32, 640, 3), (146, 42, 102), np.float32)
    score = np.full((32, 640), -7, np.float32)
    mask = np.zeros_like(score, bool)
    occ = np.zeros(640, bool)
    for start in (120, 255):
        cv2.line(strip, (start, 31), (start + 20, 1), (190, 198, 202), 2)
        cv2.line(score, (start, 31), (start + 20, 1), 4, 3)
    # The first diagonal continues over the kickplate. The second is ink.
    occ[120:123] = True
    mask[21:, 118:130] = True
    if flipped:
        strip, score, occ, mask = strip[:, ::-1], score[:, ::-1], occ[::-1], mask[:, ::-1]
    actual = protect_crossings(mask, score, occ, strip)
    assert actual[mask].all()
    if flipped:
        actual = actual[:, ::-1]
    assert actual[15, 131]
    assert not actual[:, 245:].any()
    assert not actual[:, 112].any()


def test_dark_shapes_and_single_highlights_are_left_alone():
    strip = np.full((32, 640, 3), (146, 42, 102), np.float32)
    strip[:, 40:90] = 35
    strip[8, 70] = 190
    score = np.full((32, 640), -7, np.float32)
    score[:, 40:90] = 6
    occ = np.zeros(640, bool)
    occ[42:53] = True
    mask = np.zeros_like(score, bool)
    assert not protect_crossings(mask, score, occ, strip).any()


def test_blurred_shaft_requires_occlusion_and_diagonal_shape():
    strip = np.full((32, 640, 3), (146, 42, 102), np.float32)
    score = np.full((32, 640), -7, np.float32)
    mask = np.zeros_like(score, bool)
    occ = np.zeros(640, bool)
    for start, shift in [(120, 14), (255, 14), (330, 0)]:
        cv2.line(strip, (start, 31), (start + shift, 0), (165, 134, 169), 3)
        cv2.line(score, (start, 31), (start + shift, 0), 6, 5)
    occ[120:123] = True
    occ[330:333] = True
    actual = protect_crossings(mask, score, occ, strip)
    assert actual[15, 127]
    assert not actual[:, 245:].any()
