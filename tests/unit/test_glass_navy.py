"""Low-contrast glass panels at the edge of a camera pan."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.glass import GlassTracker, Panel, _end_logo, _snap, paint, panel_patch


def _navy(i, *, printed=True, clipped=False):
    left = 245 + 2 * i
    bottom = 10 + i if clipped else 84
    rail = bottom + 25 + .07 * (np.arange(640) - left)
    g = BoardGeometry(0, 640, rail + 21, rail + 26, rail, np.ones(640, bool), 1.)
    f = np.full((360, 640, 3), (72, 74, 78), np.uint8)
    quad = np.int32([[0, -20], [106, -13], [106, 7], [0, 0]]) + np.int32([left, bottom])
    cv2.fillConvexPoly(f, quad, (81, 61, 53))
    if printed:
        cv2.putText(f, "SALE", (left + 25, bottom - 2), 0, .45, (184, 175, 165), 2)
    return f, g


@pytest.mark.parametrize("clipped", (True, False))
def test_dim_panel_acquired_before_full_top_is_visible(clipped):
    tracker = GlassTracker()
    for i in range(26):
        f, g = _navy(i, clipped=clipped)
        tracks = tracker.update(f, g, 640, 2, int(clipped))
        if i < 2:
            assert not tracks
            continue
        assert len(tracks) == 1 and tracks[0].age == i + 1
        assert abs(tracks[0].panel.left - (245 + 2 * i)) < 4
        assert abs(tracks[0].panel.height - 21) < 3
    before = f.copy()
    paint(f, [panel_patch(f, tracks[0], 1, [])])
    assert np.count_nonzero(before != f) > 4000
    assert np.array_equal(f[95:], before[95:])


def test_no_navy_detection_on_blank_fields_or_protected_clock():
    for printed in (True, False):
        tracker = GlassTracker()
        for i in range(12):
            f, g = _navy(i, printed=printed)
            boxes = [(200, 40, 410, 110)] if printed else []
            assert not tracker.update(f, g, 640, 2, 0, boxes)


def test_aligned_crowd_highlights_cannot_expand_the_track():
    # Two saturated rows of seats line up with the sponsor's margins.
    p = Panel(192, 300, 60, 0, 20, True)
    saturation = np.zeros((110, 500), np.uint8)
    saturation[40:60, 200:300] = 244
    saturation[40:44, 181:200] = 255
    saturation[57:60, 181:200] = 255
    hit = _snap(saturation, p, tracking=True)
    assert abs(hit.left - 200) < 4
    assert abs(hit.right - 300) < 2


@pytest.mark.parametrize("direction", (-1, 1))
def test_split_logo_requires_a_matching_band(direction):
    p = Panel(100, 200, 80, 0, 20, True, "blue")
    mask = np.zeros((120, 300), np.uint8)
    mask[60:80, 100:201] = 255
    side = 100 if direction < 0 else 200
    x = side + direction * np.arange(14, 23)
    mask[60:80, x] = 255
    assert 1.05 < _end_logo(mask, p, direction) < 1.25
    mask[80:110, x] = 255
    assert _end_logo(mask, p, direction) == 0
