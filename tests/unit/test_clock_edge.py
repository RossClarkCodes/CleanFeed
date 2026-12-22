"""A white score panel must not expand onto passing letters below it."""

import cv2
import numpy as np

from cleanfeed.scorebug import ScorebugTracker


def _view(position=0):
    frame = np.full((360, 640, 3), 184, np.uint8)
    frame[15:45, 18:188] = 32
    for y, label in [(28, "AAA    3     BBB    1"), (43, "SHOTS   15    18")]:
        cv2.putText(frame, label, (24, y), 0, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    frame[45:58, 18:188] = 214
    cv2.putText(frame, "6:18    2ND", (65, 55), 0, 0.44, (18, 18, 18), 1, cv2.LINE_AA)
    frame[58:60, 18:188] = 56
    frame[60:66, 32:142] = 224
    frame[62:65, 32:142:3] = 28
    frame[60:66, 27 + position:44 + position] = 54
    return frame


def test_stationary_extension_below_clock_is_kept_but_moving_print_is_not():
    tracker = ScorebugTracker()
    tracker.update(_view(), (640, 360), True)
    assert tracker.update(_view(), (640, 360), False) == [(12, 9, 195, 67)]
    assert tracker.update(_view(12), (640, 360), False) == [(12, 9, 195, 60)]
