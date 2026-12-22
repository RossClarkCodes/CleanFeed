"""Protect a moving stick across a pale, monochrome wordmark."""

import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def test_thin_blurred_shaft_over_neutral_ink():
    kick = np.full(640, 90.)
    board = BoardGeometry(0, 640, kick - 4, kick, kick - 26, np.ones(640, bool), 1.)
    tile = np.full((42, 125, 3), 216, np.uint8)
    cv2.putText(tile, "CROSS", (9, 30), 0, 1, (138, 138, 138), 3, cv2.LINE_AA)
    cleaner = IceCleaner([tile])
    image = np.full((360, 640, 3), 216, np.uint8)
    image[120:162, 300:425] = tile
    assert cleaner.update(image, board, 640)
    # The shaft crosses lettering. Its blurred centre is brighter than the
    # usual dark-pixel threshold and the two darker ends are separated.
    image[140, 331:348] = 92
    image[140, 335:344] = 107
    original = image.copy()
    paint_ice(image, cleaner.update(image, board, 640))
    assert np.array_equal(original[140, 331:348], image[140, 331:348])
    assert np.count_nonzero(original[:, 355:] != image[:, 355:]) > 500

