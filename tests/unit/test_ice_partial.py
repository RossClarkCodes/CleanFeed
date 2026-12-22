"""Off-camera samples must neither count as missing ink nor hide the play."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


@pytest.mark.parametrize("right", [False, True])
def test_export_recovers_side_crop_but_requires_current_ink(monkeypatch, right):
    tile = np.full((40, 122, 3), 229, np.uint8)
    cv2.putText(tile, "EDGE", (22, 30), 0, 1, (133, 112, 122), 4, cv2.LINE_AA)
    for x in (13, 109):
        cv2.circle(tile, (x, 20), 9, (120, 102, 112), 4)
    cleaner = IceCleaner([tile])
    target = cleaner.targets[0]
    kick = np.full(640, 88.)
    board = BoardGeometry(0, 640, kick - 5, kick, kick - 30, np.ones(640, bool), 1.)

    def frame(offset):
        result = np.full((360, 640, 3), 229, np.uint8)
        x = 640 - offset - tile.shape[1] if right else offset
        left, end = max(0, x), min(640, x + tile.shape[1])
        result[150:190, left:end] = tile[:, left - x:end - x]
        return result

    for offset in range(60, -78, -4):
        assert cleaner.update(frame(offset), board, 640, exporting=True)
    # The few points on the last character may fail to constrain shear.
    monkeypatch.setattr(target, "_align", lambda gray, guess: None)
    for offset in (-80, -84, -88, -92, -96):
        picture = frame(offset)
        patch = cleaner.update(picture, board, 640, exporting=True)
        assert patch and patch[0][2].max() == 255
        x = 627 if right else 13
        picture[159:162, x - 5:x + 5] = (21, 24, 28)
        original = picture.copy()
        paint_ice(picture, patch)
        assert np.array_equal(original[159:162, x - 5:x + 5], picture[159:162, x - 5:x + 5])
        assert np.count_nonzero(original != picture) > 150
    blank = np.full_like(picture, 229)
    assert not cleaner.update(blank, board, 640, exporting=True)

