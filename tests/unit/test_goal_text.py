"""Keep a foreground object separate from lettering above the net."""

import cv2
import numpy as np

from cleanfeed.goal_text import clear_goal_text


def _scene(word="BUY & SELL JETS TICKETS"):
    strip = np.full((32, 1180, 3), 179, np.uint8)
    cv2.putText(strip, word, (391, 21), 0, 0.52, (48, 38, 34), 2, cv2.LINE_AA)
    mask = np.zeros(strip.shape[:2], bool)
    mask[6:26, 417:500] = True
    return strip, mask, np.full(mask.shape, -2.0, np.float32), np.zeros_like(mask)


def test_goal_text_rejects_detached_letters_above_the_keeper():
    strip, mask, score, protected = _scene()
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    ink = mask & (gray < 100)
    before = mask.copy()
    after = clear_goal_text(strip, mask, score, protected)
    assert ink.sum() > 80
    assert (after & ink).sum() < ink.sum() * 0.5
    assert np.array_equal(before, mask)


def test_goal_text_keeps_a_crossing_shaft_and_nearby_dark_object():
    strip, mask, score, protected = _scene()
    cv2.line(strip, (444, 31), (454, 4), (23, 19, 21), 2)
    cv2.circle(strip, (480, 26), 2, (13, 13, 13), -1)
    obj = strip.max(2) < 25
    mask[obj] = True
    protected[11:20, 464:472] = True
    score[:, 424:432] = 5.0
    after = clear_goal_text(strip, mask, score, protected)
    assert np.all(after[obj])
    assert np.all(after[protected])
    assert np.array_equal(after[:, 424:432], mask[:, 424:432])


def test_goal_text_leaves_isolated_dark_shapes_and_busy_margins():
    for text in ("A", "BUY & SELL JETS TICKETS"):
        strip, mask, score, protected = _scene(text)
        if len(text) > 1:
            strip[26:30] = 43
        mask[:] = True
        assert np.array_equal(clear_goal_text(strip, mask, score, protected), mask)
