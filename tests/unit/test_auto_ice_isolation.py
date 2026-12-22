"""Discover lettering near protected marks without painting over those marks."""

import cv2
import numpy as np

from cleanfeed.auto_ice import AutoIce
from cleanfeed.ice import paint_ice

from .test_ice import _rink


def _moving_print(colour, *, dot_y=None, overlay=False):
    cleaner = AutoIce()
    for n in range(25):
        frame, g = _rink()
        frame[:] = (235, 231, 229)
        x = 135 + n * 2
        cv2.putText(frame, "LOOP", (x, 148), 0, .84, colour, 3, cv2.LINE_AA)
        if dot_y is not None:
            cv2.ellipse(frame, (x + 38, dot_y), (9, 4), 0, 0, 360, (185, 166, 203), -1)
        patches = cleaner.update(frame, g, 640, [(120, 120, 300, 170)] if overlay else ())
        if n < 16:
            assert not patches
    before = frame.copy()
    paint_ice(frame, patches)
    return np.any(before != frame, axis=2)


def test_letters_near_a_faceoff_dot_keep_the_dot_intact():
    changed = _moving_print((175, 122, 137), dot_y=159)
    assert changed[125:151, 180:270].sum() > 500
    assert not changed[155:].any()


def test_never_accept_merged_ink_or_an_overlay_on_retry():
    assert not _moving_print((175, 122, 137), dot_y=151).any()
    assert not _moving_print((175, 122, 137), dot_y=159, overlay=True).any()


def test_orange_ink_is_distinct_from_faint_red_ice_markings():
    assert _moving_print((128, 151, 186)).sum() > 500
    assert not _moving_print((177, 151, 188)).any()
