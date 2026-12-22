"""Isolated mixed-case lettering above a goal, with independent puck and stick checks."""

import cv2
import numpy as np

from cleanfeed.net_type import clear_net_type


def _scene():
    context = np.full((80, 960, 3), 193, np.uint8)
    strip = context[16:48]
    cv2.putText(strip, "Out Here", (361, 23), cv2.FONT_HERSHEY_DUPLEX, 0.55, (55, 52, 53), 1)
    context[48:54] = (27, 186, 214)
    cv2.line(context, (377, 58), (486, 62), (38, 42, 168), 2)
    mask = np.zeros(strip.shape[:2], bool)
    mask[7:26, 414:463] = True
    return strip, mask, np.zeros_like(mask), np.ones(mask.shape, np.float32), None, context


def test_mixed_case_letters_above_crossbar_need_visible_print_and_clear_margins():
    strip, mask, protected, score, moving, context = _scene()
    before = mask.copy()
    ink = mask & (strip[:, :, 0] < 100)
    result = clear_net_type(strip, mask, protected, score, moving, context)
    assert ink.sum() > 40
    assert (result & ink).sum() < ink.sum() * 0.1
    assert np.array_equal(mask, before)
    assert np.array_equal(clear_net_type(strip, mask, protected, score, moving, None), mask)
    covered = np.ones_like(mask)
    assert clear_net_type(strip, covered, protected, score, moving, context).all()
    context[54:] = 200
    assert np.array_equal(clear_net_type(strip, mask, protected, score, moving, context), mask)


def test_crossbar_filter_keeps_puck_motion_and_protected_pixels():
    strip, mask, protected, score, _, context = _scene()
    moving = np.zeros(mask.shape, np.uint8)
    moving[14:19, 415:420] = 1
    protected[18:22, 425:429] = True
    # A puck touches the type, and a softer streak sits on the same baseline.
    strip[20:23, 423:431] = 16
    strip[16:19, 435:441] = 61
    result = clear_net_type(strip, mask, protected, score, moving, context)
    assert (mask & ~result).any()
    assert result[20:23, 423:431].all() and result[16:19, 435:441].all()
    assert result[moving != 0].all() and result[protected].all()


def test_crossbar_filter_keeps_connected_shaft_and_confident_foreground():
    strip, mask, protected, score, moving, context = _scene()
    strip[16:, 424:427] = 56
    mask[16:, 424:427] = True
    score[10:25, 415:420] = 6
    result = clear_net_type(strip, mask, protected, score, moving, context)
    assert result[16:, 424:427].all()
    assert np.array_equal(result[score > 5], mask[score > 5])
