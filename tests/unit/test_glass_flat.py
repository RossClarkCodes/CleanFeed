"""Glass panels on shallow curves must remain attached through camera pans."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.glass import GlassTracker, paint, panel_patch


def _shallow(colour, dx=0, print_text=True):
    x = np.arange(640)
    rail = 126 - .06 * (x - 100 - dx)
    g = BoardGeometry(0, 640, rail + 24, rail + 29, rail, np.ones(640, bool), 1.)
    f = np.full((360, 640, 3), (70, 74, 69), np.uint8)
    quad = np.int32([[100, 75], [216, 68], [216, 91], [100, 98]])
    quad[:, 0] += dx
    cv2.fillConvexPoly(f, quad, colour)
    if print_text:
        cv2.putText(f, "SALE", (126 + dx, 88), 0, .5, (219, 214, 211), 2)
    return f, g


@pytest.mark.parametrize("colour", [(29, 22, 25), (136, 97, 25)])
def test_shallow_sign_does_not_flash_or_paint_over_clock(colour):
    tracker = GlassTracker()
    for i in range(28):
        f, g = _shallow(colour, 2 * i)
        boxes = [(0, 0, 165, 115)] if i > 18 else []
        tracks = tracker.update(f, g, 640, 2, 0, boxes)
        if i < 2:
            assert not tracks
            continue
        assert len(tracks) == 1 and tracks[0].age == i + 1
        assert abs(tracks[0].panel.right - (216 + 2 * i)) < 5
    before = f.copy()
    paint(f, [panel_patch(f, tracks[0], 1, boxes)])
    assert np.array_equal(f[:, :165], before[:, :165])
    assert np.array_equal(f[109:], before[109:])
    assert np.count_nonzero(f != before) > 1000


def test_solid_field_without_print_is_not_a_panel():
    tracker = GlassTracker()
    f, g = _shallow((29, 22, 25), print_text=False)
    for _ in range(10):
        assert not tracker.update(f, g, 640, 0, 0)
