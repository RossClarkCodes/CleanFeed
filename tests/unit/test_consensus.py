"""Real-time history and three-frame export guards for board lettering."""
from __future__ import annotations

import cv2
import numpy as np

from cleanfeed.consensus import InkConsensus
from cleanfeed.deglint import Observation, resolve


def _sample(x=0):
    gray = np.full((32, 640), 210, np.uint8)
    for k in range(0, 600, 85):
        cv2.rectangle(gray, (k + x + 20, 4), (k + x + 45, 28), 61, -1)
    score = np.full(gray.shape, -4., np.float32)
    mask = np.zeros_like(gray, bool)
    return Observation(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), gray, mask,
                       np.arange(640) - x, score, np.zeros(640, bool), None, mask.copy())


def test_pan_clears_one_frame_of_lettering_and_preserves_crossings():
    a, b, c = _sample(), _sample(2), _sample(4)
    c.coords = np.arange(640) - 2
    b.keep[7:25, 26:43] = True
    b.protected[8:10, 28:42] = True
    b.moving = np.zeros_like(b.gray)
    b.moving[17:20, 27:41] = 1
    b.pixels[21:23, 27:41] = (30, 60, 183)
    b.score[13:15, 27:40] = 7.
    out = resolve(a, b, c)
    assert not out[10:12, 28:41].any()
    assert out[8:10, 28:42].all()
    assert out[13:15, 27:40].all()
    assert out[17:20, 27:41].all()
    assert out[21:23, 27:41].all()
    assert b.keep[7:25, 26:43].all()


def test_hole_repair_and_discontinuities():
    a, b, c = _sample(), _sample(), _sample()
    a.keep[8:27, 26:43] = c.keep[8:27, 26:43] = True
    assert resolve(a, b, c)[8:27, 26:43].all()
    assert resolve(a, None, c) is None
    assert resolve(None, b, c) is None
    c.coords = None
    assert resolve(a, b, c) is None


def test_longer_history_respects_cut_new_colour_and_faint_puck():
    tracker = InkConsensus()
    s = _sample()

    def step():
        return tracker.update(s.pixels.copy(), s.gray.copy(), s.keep, 0, 0, s.blocked, s.score)

    for _ in range(19):
        step()
    s.keep[5:26, 22:42] = True
    s.gray[9:11, 26:39] = 53
    s.pixels[9:11, 26:39] = 53
    s.pixels[20:23, 26:39] = (25, 95, 175)
    out = step()
    assert out[9:11, 26:39].all()
    assert out[20:23, 26:39].all()
    assert not out[14:16, 26:38].any()
    tracker.reset()
    assert np.array_equal(step(), s.keep)

def test_new_low_contrast_puck_does_not_match_both_neighbours():
    a, b, c = _sample(), _sample(), _sample()
    b.keep[12:15, 24:38] = True
    b.gray[12:15, 24:38] = 52
    b.pixels[12:15, 24:38] = 52
    assert resolve(a, b, c)[12:15, 24:38].all()


def test_export_preserves_order_and_flushes_both_endpoints():
    from cleanfeed.pipeline import build_default
    from tests.unit.test_engine import rink_frame

    frames = [rink_frame(True) for _ in range(8)]
    frames.insert(3, np.full_like(frames[0], (15, 137, 35)))
    for idx, frame in enumerate(frames):
        frame[-2:] = idx
    output = list(build_default(device="cpu").process_stream(iter(frames)))
    assert len(output) == len(frames)
    for idx, (source, result) in enumerate(output):
        assert source is frames[idx]
        assert (result.output[-2:] == idx).all()
    assert not output[3][1].edited
