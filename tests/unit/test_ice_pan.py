"""Sponsor stability on a partial exit, a camera reversal and foreground crossings."""

import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _scene():
    tile = np.full((38, 138, 3), 228, np.uint8)
    cv2.putText(tile, "RINK", (8, 30), 0, 1.18, (142, 105, 111), 5, cv2.LINE_AA)
    cv2.circle(tile, (118, 19), 12, (126, 119, 121), -1)
    top = np.full(640, 85.)
    board = BoardGeometry(0, 640, top - 4, top, top - 27, np.ones(640, bool), 1.)

    def frame(x):
        out = np.full((360, 640, 3), 228, np.uint8)
        out[130:168, max(0, x):x + 138] = tile[:, max(0, -x):]
        return out

    return IceCleaner([tile]), board, frame


def test_lost_keypoints_at_edge_require_visible_ink(monkeypatch):
    cleaner, board, frame = _scene()
    for x in range(80, -60, -7):
        assert cleaner.update(frame(x), board, 640)
    monkeypatch.setattr(cleaner.targets[0], "_align", lambda gray, guess: None)
    assert cleaner.update(frame(-60), board, 640)
    assert not cleaner.update(np.full_like(frame(-67), 228), board, 640)


def test_no_blink_on_slow_reversal_and_gentle_restart_after_overlay():
    cleaner, board, frame = _scene()
    for x in [*range(48, -46, -1), *range(-46, 48)]:
        patch = cleaner.update(frame(x), board, 640)
        assert patch and patch[0][2].max() == 255
    assert not cleaner.update(frame(48), board, 640, boxes=[(120, 128, 180, 165)])
    levels = [int(cleaner.update(frame(48), board, 640)[0][2].max()) for _ in range(9)]
    assert 0 < levels[0] <= 32 and levels[-1] == 255
    assert np.max(np.abs(np.diff(levels))) <= 32


def test_pale_jersey_over_dark_sponsor_is_preserved():
    cleaner, board, frame = _scene()
    assert cleaner.update(frame(100), board, 640)
    image = frame(100)
    image[141:158, 210:226] = (208, 207, 198)
    image[146:149, 210:226] = (98, 155, 99)
    original = image.copy()
    paint_ice(image, cleaner.update(image, board, 640))
    assert np.array_equal(original[142:157, 211:225], image[142:157, 211:225])
    assert np.count_nonzero(original[:, :200] != image[:, :200]) > 1500


def test_fast_exit_is_monotone_through_one_lost_alignment(monkeypatch):
    cleaner, board, frame = _scene()
    levels = []
    for x in range(100, -126, -8):
        with monkeypatch.context() as temporary:
            if x == -52:
                temporary.setattr(cleaner.targets[0], "_align", lambda gray, guess: None)
            patch = cleaner.update(frame(x), board, 640)
            levels.append(int(patch[0][2].max()) if patch else 0)
    steps = np.diff(levels)
    assert levels[0] == 255 and levels[-1] == 0
    assert steps.max() <= 0 and steps.min() >= -48
