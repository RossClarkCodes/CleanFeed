"""Foreground supports, partial visibility and safeguarding for near-side ice."""
import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _sample(kind):
    if kind == "word":
        tile = np.full((24, 186, 3), 224, np.uint8)
        for i in range(7, 173, 11):
            cv2.rectangle(tile, (i, 8), (i + 5, 15), (208, 164, 149), -1)
    else:
        tile = np.full((48, 115, 3), 224, np.uint8)
        cv2.ellipse(tile, (57, 24), (50, 18), 0, 0, 360, (140, 139, 138), 1)
        cv2.ellipse(tile, (57, 24), (47, 17), 0, 0, 360, (116, 116, 222), -1)
        tile[24:][tile[24:, :, 0] == 116] = (190, 118, 120)
        tile[19:30, 9:106] = 224
        cv2.putText(tile, "RINK", (31, 28), 0, .38, (118, 117, 116), 2)
    return tile


def _frame(tile, x, y, posts=True):
    f = np.full((360, 640, 3), 224, np.uint8)
    bottom = min(360, y + len(tile))
    f[y:bottom, x:x + tile.shape[1]] = tile[:bottom - y]
    if posts:
        f[240:, 311:315] = 95
        f[240:, 359:362] = 95
    edge = np.full(640, 123.)
    return f, BoardGeometry(0, 640, edge - 4, edge, edge - 27, np.ones(640, bool), 1.)


@pytest.mark.parametrize("kind", ["word", "oval"])
def test_ice_through_posts_preserves_clipped_foreground(kind):
    tile = _sample(kind)
    cleaner = IceCleaner([tile])
    for i in range(16):
        frame, g = _frame(tile, 255 + i, 318 + i)
        cv2.line(frame, (275, 288), (301, 352), (52, 57, 66), 1)
        cv2.circle(frame, (330, 335 + i), 2, (20, 24, 24), -1)
        original = frame.copy()
        patches = cleaner.update(frame, g, 640)
        assert len(patches) == 1
        paint_ice(frame, patches)
        protected = (original.max(axis=2) <= 95)
        assert np.array_equal(frame[protected], original[protected])
        assert np.count_nonzero(frame != original) > 900


@pytest.mark.parametrize("kind", ["word", "oval"])
def test_ice_rejects_no_glass_or_covered_by_graphics(kind):
    tile = _sample(kind)
    cleaner = IceCleaner([tile])
    frame, g = _frame(tile, 255, 308, False)
    assert not cleaner.update(frame, g, 640)
    frame, g = _frame(tile, 255, 308)
    assert not cleaner.update(frame, g, 640, [(237, 326, 491, 350)])
    assert cleaner.update(frame, g, 640)
    g.kick_bottom[:] = 321
    assert not cleaner.update(frame, g, 640)


def test_fast_oval_entry_waits_for_the_pan_to_settle():
    tile = _sample("oval")
    cleaner = IceCleaner([tile])
    for offset in range(24):
        frame, g = _frame(tile, 255, 306)
        frame = np.roll(frame, -275 + 5 * offset, axis=1)
        assert not cleaner.update(frame, g, 640)
    for _ in range(10):
        patches = cleaner.update(frame, g, 640)
    assert patches
