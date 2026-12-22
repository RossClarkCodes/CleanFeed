"""Bounded export timing on a known, moving print."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice
from cleanfeed.ice_window import IceFrame, IceWindow


def _rink(offset):
    f = np.full((360, 640, 3), (235, 231, 229), np.uint8)
    cv2.putText(f, "LOOP", (135 + offset, 148), 0, .84, (175, 122, 137), 3, cv2.LINE_AA)
    top = np.full(640, 85.)
    return f, BoardGeometry(0, 640, top - 4, top, top - 27, np.ones(640, bool), 1.)


def _track(start, end, length, barrier=None, barrier_at=3):
    sample = _rink(0)[0][116:162, 128:222].copy()
    tracker = IceCleaner([sample])
    tracker.index = 4 if start else 0
    win = IceWindow()
    results = []
    for j in range(length):
        f, g = _rink(j)
        cut = j == barrier_at and barrier == "cut"
        boxes = []
        if j == barrier_at:
            if barrier == "graphic":
                boxes = [(149, 135, 185, 142)]
            if barrier == "blank":
                f[:] = 238
            if barrier == "puck":
                cv2.circle(f, (174, 140), 2, (16, 13, 13), -1)
        if start <= j < end:
            patches = tracker.update(f, g, 640, boxes)
            assert patches
        else:
            tracker.matches = []
            patches = []
        data = {"ice": patches, "g": g}
        if j == barrier_at and barrier == "no_board":
            data = None
        snap = IceFrame((data, 1., cut), tracker, f, boxes, 640)
        results.append((f, data))
        assert win.append(snap) == (j >= win.limit)
        assert len(win.pending) <= win.limit
    while win.pending:
        win.finish()
    return results


def _strengths(seq):
    return [int(a["ice"][0][2].max()) if a and a["ice"] else 0 for _, a in seq]


def test_ice_export_recovers_to_start_and_keeps_native_puck():
    seq = _track(6, 14, 14, "puck")
    assert _strengths(seq) == [255] * 14
    frame, data = seq[3]
    before = frame.copy()
    paint_ice(frame, data["ice"])
    dark = before.max(axis=2) < 75
    assert dark.any() and np.array_equal(before[dark], frame[dark])
    assert np.count_nonzero(before != frame) > 800


@pytest.mark.parametrize("barrier", ["blank", "graphic", "no_board", "cut"])
def test_ice_export_recovery_stops_at_boundaries(barrier):
    strength = _strengths(_track(6, 14, 14, barrier))
    assert not any(strength[:3])
    assert bool(strength[3]) == (barrier == "cut")
    assert strength[4] > 0 and strength[-1] == 255


def test_ice_export_no_blink_from_a_short_lived_lock():
    assert not any(_strengths(_track(0, 3, 16)))


def test_ice_export_soft_release_does_not_fade_to_a_cut_or_eof():
    assert _strengths(_track(0, 9, 11)) == [255, 255, 223, 191, 159, 128, 96, 64, 32, 0, 0]
    assert _strengths(_track(0, 9, 11, "cut", 9)) == [255] * 9 + [0, 0]
    assert _strengths(_track(0, 2, 2)) == [255, 255]


def test_ice_export_chases_long_pan_and_bounds_native_queue():
    strength = _strengths(_track(67, 78, 78))
    assert strength[:5] == [0] * 5
    assert strength[5:13] == [32, 64, 96, 128, 159, 191, 223, 255]
    assert strength[13:] == [255] * 65
    assert IceWindow(1920 * 1080 * 3).limit == 64
    assert 8 <= IceWindow(3840 * 2160 * 3).limit < 18
