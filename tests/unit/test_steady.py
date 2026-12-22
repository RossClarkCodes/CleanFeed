"""Temporal decisions must not blend a moving puck into the background."""
from __future__ import annotations

import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.steady import BoardHistory


def test_stable_lettering_then_foreground_and_reset():
    w = 384
    image = np.full((32, w, 3), 195, np.float32)
    image[4:26, 151:177] = (88, 108, 31)
    background = np.zeros((32, w), bool)
    score = np.full((32, w), -4., np.float32)
    g = BoardGeometry(0, w, np.full(w, 124.), np.full(w, 133.), np.full(w, 80.), np.ones(w, bool), 1.)
    history = BoardHistory()
    history.update(image, background, g, 0., score)
    ink = background.copy()
    ink[7:20, 158:174] = True
    assert not history.update(image, ink, g, 0., score).any()
    # Repeated ink is stationary, the new puck and sleeve must appear immediately.
    image[11:13, 160:166] = 24
    image[17:19, 161:169] = (31, 24, 178)
    mask = history.update(image, ink, g, 0., score)
    assert mask[11:13, 160:166].all()
    assert mask[17:19, 161:169].all()
    assert not mask[7:10].any()
    history.reset()
    assert np.array_equal(history.update(image, ink, g, 0., score), ink)


def test_pan_does_not_copy_masks_to_newly_visible_panels():
    w = 256
    strip = np.zeros((32, w, 3), np.float32)
    strip[:] = (107, 84, 45)
    score = np.full((32, w), -3., np.float32)
    g = BoardGeometry(0, w, np.full(w, 90.), np.full(w, 96.), np.full(w, 50.), np.ones(w, bool), 1.)
    t = BoardHistory()
    t.update(strip, np.zeros((32, w), bool), g, 0, score)
    original = np.ones((32, w), bool)
    assert t.update(strip, original, g, 12, score)[:, :12].all()



def test_export_confirms_first_frame_without_retiming():
    from cleanfeed.pipeline import build_default
    from tests.unit.test_engine import BOARD_TOP, KICK_TOP, rink_frame

    p = build_default(device="cpu")
    f = rink_frame(True)
    g = f.copy()
    g[-4:] = 42
    src = f.copy()
    frames = list(p.process_stream([f, g]))
    assert len(frames) == 2
    assert frames[0][1].edited
    assert frames[0][1].output[BOARD_TOP + 10:KICK_TOP - 10, 345:390].min() > 170
    assert (frames[1][1].output[-4:] == 42).all()
    assert np.array_equal(f, src)


def test_export_never_borrows_across_cut_or_end_of_input():
    from cleanfeed.pipeline import build_default
    from tests.unit.test_engine import rink_frame

    p = build_default(device="cpu")
    assert not list(p.process_stream([]))
    a = rink_frame(True)
    b = np.full_like(a, (124, 77, 41))
    results = list(p.process_stream([a, b, a]))
    assert len(results) == 3
    assert all(not r.edited and np.array_equal(f, r.output) for f, r in results)

