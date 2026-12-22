"""Sloped glass ads, camera motion, score graphics and reset behaviour."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.glass import GlassTracker, paint, panel_patch


def _scene(offset=0, flip=False):
    xx = np.arange(640)
    top = 128 + .24 * (xx - 320)
    img = np.full((360, 640, 3), (71, 68, 67), np.uint8)
    pts = np.int32([[380, 78], [488, 100], [488, 124], [380, 102]]) + [offset, 0]
    cv2.fillConvexPoly(img, pts.astype(np.int32), (187, 187, 187))
    cv2.putText(img, "SALE", (408 + offset, 104), 0, .5, (22, 22, 22), 2)
    if flip:
        img, top = img[:, ::-1].copy(), top[::-1].copy()
    return img, BoardGeometry(0, 640, top + 23, top + 28, top, np.ones(640, bool), 1.)


@pytest.mark.parametrize("flip", (False, True))
def test_sponsor_moves_with_glass_and_preserves_score(flip):
    t = GlassTracker()
    visible = []
    for i in range(16):
        f, g = _scene(i * 2, flip)
        tracks = t.update(f, g, 640, -2 if flip else 2, 0)
        visible.append(len(tracks))
    assert not any(visible[:2])
    assert visible[2:] == [1] * 14
    assert abs(tracks[0].panel.centre - (176 if flip else 464)) < 5
    original = f.copy()
    score = (0, 0, 640, 97)
    patch = panel_patch(f, tracks[0], 1., [score])
    assert patch is not None
    paint(f, [patch])
    assert np.array_equal(f[:97], original[:97])
    assert np.array_equal(f[139:], original[139:])
    assert np.count_nonzero(f != original) > 1900
    t.reset()
    assert t.update(original, g, 640, 0, 0) == []


def test_ignore_horizontal_clock_and_flat_crowd():
    f, g = _scene()
    f[:] = 44
    f[78:103, 312:440] = 180
    cv2.putText(f, "2 - 1", (340, 97), 0, .63, (10, 10, 10), 2)
    tracker = GlassTracker()
    for _ in range(10):
        assert tracker.update(f, g, 640, 0, 0) == []



def test_reject_bright_crowd_with_no_lower_border():
    f, g = _scene()
    f[:] = 106
    cv2.fillConvexPoly(f, np.int32([[380, 78], [488, 100], [488, 124], [380, 102]]), (124, 124, 124))
    from cleanfeed.glass import Panel, _printed_face

    assert not _printed_face(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), Panel(380, 488, 113, .2, 24))

