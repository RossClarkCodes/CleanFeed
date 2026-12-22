"""A pan must not reveal stationary print or erase a moving player or the score."""

import cv2
import numpy as np

from cleanfeed import scorebug
from cleanfeed.deglint import Observation, resolve


def _score():
    f = np.full((360, 640, 3), 205, np.uint8)
    f[15:46, 32:147] = (45, 26, 18)
    for lab, row in (("AAA 2  3:47", 29), ("BBB 0   2ND", 44)):
        cv2.putText(f, lab, (35, row), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1, cv2.LINE_AA)
    return f


def test_overlay_requires_current_glyph_edges_even_during_detector_failure(monkeypatch):
    tracker = scorebug.ScorebugTracker()
    f = _score()
    assert not tracker.update(f, (1280, 720), False)
    box = tracker.update(f, (1280, 720), False)
    assert len(box) == 1
    monkeypatch.setattr(scorebug, "_is_graphic", lambda *a: False)
    for _ in range(8):
        f[50:60] = 118
        assert tracker.update(f, (1280, 720), False) == box
    assert not tracker.update(np.roll(f, 9, axis=1), (1280, 720), False)
    assert not tracker.update(f, (1280, 720), False)


def _observation():
    gray = np.full((32, 640), 206, np.uint8)
    for x in range(20, 610, 20):
        gray[4:27, x:x+5] = 124
    pixels = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    mask = np.zeros_like(gray, bool)
    return Observation(pixels, gray, mask, np.arange(640), np.full(gray.shape, -3., np.float32),
                       np.zeros(640, bool), np.zeros_like(gray), mask.copy())


def test_motion_signal_is_vetoed_only_over_exposed_print():
    a, b, c = _observation(), _observation(), _observation()
    b.keep[11:14, 18:165] = True
    b.moving[11:14, 18:165] = 1
    b.blocked[42] = True
    b.protected[11:14, 60:65] = True
    b.score[11:14, 80:85] = .5
    b.gray[11:14, 100:105] = 118
    b.pixels[11:14, 100:105] = 118
    b.gray[11:14, 120:125] = 61
    b.pixels[11:14, 120:125] = 61
    c.keep[8:17, 140:145] = True
    result = resolve(a, b, c)
    assert not result[11:14, 20:25].any()
    for x in range(40, 141, 20):
        assert result[11:14, x:x+5].all()
    assert b.keep[11:14, 20:25].all()
