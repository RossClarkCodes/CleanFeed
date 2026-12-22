"""Motion cues for a blurred puck crossing print on a distant board."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from cleanfeed.frames import CpuFrame
from cleanfeed.geometry import BoardGeometry
from cleanfeed.guard import ForegroundGuard


def _board():
    board = np.full((32, 290), 210, np.uint8)
    cv2.putText(board, "HOME ICE ADVANTAGE", (4, 25), cv2.FONT_HERSHEY_SIMPLEX, .8, 28, 2)
    return board.astype(np.float32)


@pytest.mark.parametrize("direction", (-1, 1))
def test_motion_recovers_blurred_puck_on_black_letters(direction):
    board = _board()
    guard = ForegroundGuard()
    for frame, left in enumerate((5, 7, 3)):
        # The camera pans left at two pixels per frame and the detector's
        # crop also changes. The streak travels independently of both.
        start = left + 2 * frame
        strip = board[:, start:start + 230].copy()
        centre = 122 + (frame - 2) * direction * 13 - start
        streak = np.s_[12:15, centre - 5:centre + 5]
        strip[streak] *= .7
        score = np.full_like(strip, -5.)
        mask = guard._moving_streaks(strip, left, -2., 22., score)
        if frame < 2:
            assert mask is None
    assert mask is not None
    assert np.all(mask[streak])
    assert mask.mean() < .06
    guard.reset()
    assert guard._moving_streaks(strip, left, -2., 22., score) is None


def test_print_and_one_off_ad_change_do_not_look_like_a_puck():
    board = _board()
    guard = ForegroundGuard()
    for frame in range(7):
        strip = board[:, 2 * frame:2 * frame + 230].copy()
        if frame >= 3:
            strip = np.flip(strip, axis=0).copy()
        mask = guard._moving_streaks(strip, 0, -2., 22., np.full_like(strip, -5.))
        assert mask is None or not mask.any()


def test_white_tape_extends_beyond_a_detected_player(monkeypatch):
    """The segmentation can lose a near-white stick tip against the panel."""
    guard = ForegroundGuard()
    strip = np.full((32, 120, 3), 217, np.float32)
    strip[15:18, 40:56] = 201
    strip[15:18, 90:106] = 201
    score = np.full(strip.shape[:2], -6., np.float32)
    score[:, 56:65] = 5.
    monkeypatch.setattr(guard, "_predict", lambda *_: (strip, score))
    geom = BoardGeometry(0, 120, np.full(120, 42.), np.full(120, 47.),
                         np.full(120, 20.), np.ones(120, bool), 1.)
    frame = CpuFrame(np.full((64, 120, 3), 220, np.uint8))
    _, mask = guard.update(frame, geom, 0., np.zeros(120, bool))
    assert mask[15:18, 40:56].all()
    assert not mask[15:18, 90:106].any()
