"""Standalone synthetic checks for the optional registration helper."""
import cv2
import numpy as np

from cleanfeed.headink import HeadInk


def feed(previously_exposed=True):
    h = HeadInk()
    y = np.full((32, 640), 188, np.uint8)
    cv2.putText(y, "SPORTS TICKETS AT THE RINK", (10, 27), cv2.FONT_HERSHEY_SIMPLEX,
                .91, 39, 4, lineType=cv2.LINE_AA)
    occ = np.zeros(640, bool)
    top = np.full(640, 210, np.float32)
    kick = top + 45
    moving = np.zeros_like(y)
    score = np.full(y.shape, -4, np.float32)
    m = np.full(y.shape, not previously_exposed, bool)
    def step():
        return h.update(cv2.cvtColor(y, cv2.COLOR_GRAY2BGR), y, m, 0, 0, occ, score, moving, top, kick)
    for _ in range(38):
        step()
    y = y.copy()
    m = y < 140
    return step, y, m, occ, moving, score, h


def test_recognises_previously_revealed_print_above_an_athlete():
    step, y, m, occ, moving, score, h = feed()
    occ[130:162] = True
    score[:, 130:162] = 2.7
    m[24:, 130:162] = True
    kept = step()
    assert (m[:22, 130:162] & ~kept[:22, 130:162]).sum() >= 50
    assert kept[24:, 130:162].all()


def test_does_not_clear_new_dark_objects_on_a_letter():
    step, y, m, occ, moving, score, h = feed()
    y[13:16, 100:140] = 12
    m[13:16, 100:140] = True
    moving[13:16, 100:140] = 1
    assert step()[13:16, 100:140].all()


def test_does_not_reinforce_unseen_background_or_cross_a_cut():
    step, y, m, occ, moving, score, h = feed(False)
    assert np.array_equal(step(), m)
    step, y, m, occ, moving, score, h = feed()
    h.reset()
    assert np.array_equal(step(), m)
