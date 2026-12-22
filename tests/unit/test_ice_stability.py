"""Rink profile matching, boundary transitions, and native-resolution protection."""
import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _logo(word):
    tile = np.full((40, 110, 3), (232, 229, 233), np.uint8)
    cv2.putText(tile, word, (10, 28), 0, .92, (154, 128, 156), 3, cv2.LINE_AA)
    return tile


@pytest.mark.parametrize("right", [False, True])
def test_camera_pan_tapers_clipped_logos(right):
    top = np.full(640, 95.)
    board = BoardGeometry(0, 640, top - 5, top, top - 29, np.ones(640, bool), 1.)
    tile = _logo("LAKE")
    cleaner = IceCleaner([_logo("BALL"), tile, _logo("KITE")])
    levels = []
    for i in range(60):
        image = np.full((360, 640, 3), (232, 229, 233), np.uint8)
        x = 80 - 3 * i
        if right:
            x = 640 - 110 - x
        image[180:220, max(x, 0):min(x + 110, 640)] = tile[:, max(-x, 0):min(110, 640 - x)]
        patches = cleaner.update(image, board, 640)
        assert len(patches) <= 1
        levels.append(int(patches[0][2].max()) if patches else 0)
    assert min(levels[:20]) == 255
    assert max(levels[-5:]) == 0
    assert np.abs(np.diff(levels)).max() < 48
    assert sum(0 < level < 255 for level in levels) >= 10


def test_native_detail_guard_matches_per_channel_reference():
    rng = np.random.default_rng(472)
    original = rng.integers(125, 254, (112, 230, 3), dtype=np.uint8)
    original[45:47, 5:120] = (24, 21, 33)
    original[72, 3:145] = (247, 55, 173)
    original[74, 140:182] = (72, 72, 72)
    floor = rng.integers(62, 131, (56, 115, 3), dtype=np.uint8)
    alpha = rng.integers(0, 256, (56, 115), dtype=np.uint8)
    shade = np.float32([239.3, 232.85, 231.6])
    updated = original.copy()
    paint_ice(updated, [((0, 0, 230, 112), floor, alpha, 83, shade)])
    keep = (original < cv2.resize(floor, (230, 112))).any(2) | (original.max(2) < 83)
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    weight = (cv2.resize(alpha, (230, 112)).astype(np.float32) * ~keep / 255)[..., None]
    reference = (weight * shade + (1 - weight) * original + .5).astype(np.uint8)
    assert cv2.absdiff(updated, reference).max() <= 1
    assert np.array_equal(updated[keep], original[keep])
    assert np.count_nonzero(updated != original) > 10000
