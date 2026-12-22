"""Protect a stick passing over a small blue wordmark."""

import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def test_compact_ink_keeps_faint_shaft_between_two_dark_ends():
    tile = np.full((34, 74, 3), 221, np.uint8)
    for j in range(9):
        x, y = 5 + j * 7, 4 + j * 2
        tile[y:y + 8, x:x + 5] = (173, 141, 137)
    target = IceCleaner([tile]).targets[0]
    assert target.compact_blue
    frame = np.full((360, 640, 3), 221, np.uint8)
    frame[160:194, 210:284] = tile
    rail = np.full(640, 90.)
    geometry = BoardGeometry(0, 640, rail - 4, rail, rail - 27, np.ones(640, bool), 1.)
    cv2.line(frame, (230, 175), (255, 177), (145, 145, 145), 1)
    for x, y in ((230, 175), (255, 177)):
        cv2.circle(frame, (x, y), 1, (38, 38, 38), -1)
    before = frame.copy()
    mat = np.float32([[1, 0, 210], [0, 1, 160]])
    patch = target.patch(frame, mat, geometry, 1, ())
    paint_ice(frame, [patch])
    assert np.array_equal(frame[176, 244], before[176, 244])
    assert frame[168, 217].min() > 210
