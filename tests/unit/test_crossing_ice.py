"""Separate skates from verified coloured sponsors at display resolution."""
import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _board(width=640):
    kick = np.full(width, 85. * width / 640)
    return BoardGeometry(0, width, kick-4, kick, kick-28, np.ones(width, bool), 1.)


def _oval():
    ref = np.full((61, 121, 3), 207, np.uint8)
    cv2.ellipse(ref, (60, 30), (54, 21), 3, 0, 360, (121, 175, 201), -1)
    cv2.ellipse(ref, (60, 30), (29, 15), 3, 0, 360, (170, 145, 125), -1)
    cv2.putText(ref, "Ice rink", (30, 34), 0, .40, (215, 215, 215), 1)
    small = np.full((360, 640, 3), 207, np.uint8)
    small[261:322, 381:502] = ref
    cleaner = IceCleaner([ref])
    assert cleaner.targets[0].near == "gold"
    return small, cleaner


def test_gold_oval_keeps_uprights_puck_and_crossing_skate():
    small, cleaner = _oval()
    small[222:339, 442:446] = 80
    small[240:293, 429:434] = 25
    small[290:294, 419:434] = 37
    cv2.circle(small, (466, 286), 2, (23, 20, 27), -1)
    frame = cv2.resize(small, (1280, 720), interpolation=cv2.INTER_NEAREST)
    before = frame.copy()
    patches = cleaner.update(small, _board(1280), 1280)
    assert len(patches) == 1
    paint_ice(frame, patches)
    dark = before.max(2) < 100
    ink = np.ptp(before, axis=2) > 30
    assert np.array_equal(frame[dark], before[dark])
    assert np.mean(np.ptp(frame, axis=2)[ink] < 16) > .70


def test_gold_oval_skips_graphics_and_needs_both_colours():
    small, cleaner = _oval()
    assert not cleaner.update(small, _board(), 640, [(394, 280, 537, 320)])
    small[274:292, 461:497] = 251
    assert not cleaner.update(small, _board(), 640)
    small, cleaner = _oval()
    small[small[:,:,0] > small[:,:,2]] = (121, 175, 201)
    assert not cleaner.update(small, _board(), 640)


def test_diagonal_red_strokes_remain_clean_beside_a_moving_skate():
    ref = np.full((66, 158, 3), 214, np.uint8)
    for y in (9, 17):
        cv2.line(ref, (8, y), (145, y+37), (124, 109, 193), 4)
    target = IceCleaner([ref]).targets[0]
    assert target.red_ink and target.entry_side
    mat = np.float32([[1, 0, 209], [0, 1, 99]])
    for x in range(260, 310, 8):
        small = np.full((360, 640, 3), 214, np.uint8)
        small[99:165, 209:367] = ref
        small[94:152, x:x+8] = (29, 31, 36)
        small[129:141, x:x+8] = (104, 131, 96)
        before = small.copy()
        patch = target.patch(small, mat, _board(), 1, ())
        assert patch
        paint_ice(small, [patch])
        assert np.array_equal(small[94:152, x:x+8], before[94:152, x:x+8])
        # Past the native two-pixel equipment margin, do not carry the
        # larger player safety box out into the printed lettering.
        side = np.s_[112:153, x+11:x+15]
        exposed = before[side][:,:,2] == 193
        assert exposed.any() and small[side][exposed].min() > 203


