"""Corner adverts with weak luminance contrast and wide score overlays."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.glass import GlassTracker, Panel, _join, paint, panel_patch
from cleanfeed.scorebug import ScorebugTracker


@pytest.mark.parametrize("flip", (False, True))
def test_dark_blue_panels_follow_the_glass_and_not_the_score(flip):
    x = np.arange(640)
    rail = 126 + .20 * (x - 320)
    if flip:
        rail = rail[::-1]
    g = BoardGeometry(0, 640, rail + 24, rail + 29, rail, np.ones(640, bool), 1.)
    tracker = GlassTracker()
    for i in range(12):
        f = np.full((360, 640, 3), (59, 68, 61), np.uint8)
        quad = np.int32([[380, 78], [488, 100], [488, 124], [380, 102]])
        quad[:, 0] += i
        cv2.fillConvexPoly(f, quad, (138, 69, 31))
        cv2.putText(f, "SALE", (408 + i, 104), 0, .5, (215, 214, 208), 1)
        if flip:
            f = cv2.flip(f, 1)
        tracks = tracker.update(f, g, 640, -1 if flip else 1, 0)
        if i < 2:
            assert not tracks
        else:
            assert len(tracks) == 1 and tracks[0].panel.colour
    patch = panel_patch(f, tracks[0], 1, [(0, 0, 640, 96)])
    assert patch is not None
    before = f.copy()
    paint(f, [patch])
    assert np.array_equal(f[:96], before[:96])
    assert np.array_equal(f[136:], before[136:])
    assert np.count_nonzero(f != before) > 1000


def test_split_sign_merges_and_unrelated_signs_remain_separate():
    joined = _join([Panel(70, 119, 90, .2, 22), Panel(117, 160, 99, .2, 22), Panel(170, 220, 110, .2, 22)])
    assert [(p.left, p.right) for p in joined] == [(70, 160), (170, 220)]


def test_slim_clock_with_period_wing():
    tracker = ScorebugTracker()
    for i in range(3):
        f = np.random.default_rng(i).integers(90, 170, (360, 640, 3), dtype=np.uint8)
        f[16:40, 157:494] = (28, 12, 10)
        cv2.putText(f, "NORTH 0   1 SOUTH   2ND    15:23", (220, 36), 0, .53, (252, 252, 252), 2, cv2.LINE_AA)
        boxes = tracker.update(f, (640, 360), i == 0)
    assert any(x0 <= 157 and x1 >= 494 and y1 >= 40 for x0, _, x1, y1 in boxes)
