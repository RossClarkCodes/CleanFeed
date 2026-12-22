"""Safety checks for player and equipment edges against neutral print."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from cleanfeed.crossing import protect_crossings


@pytest.mark.parametrize("mirror", [False, True])
def test_helmet_jersey_and_glove_gaps_on_white_boards(mirror):
    strip = np.full((32, 240, 3), 193, np.float32)
    score = np.full(strip.shape[:2], -8, np.float32)
    occ = np.zeros(240, bool)
    # Two similar silhouettes. Only the first continues across the rail.
    for cx in (40, 160):
        cv2.circle(strip, (cx, 8), 7, (164, 164, 164), -1)
        cv2.circle(score, (cx, 8), 7, 6, -1)
        strip[13:, cx-9:cx+9] = 55
        score[13:, cx-9:cx+9] = 6
        strip[15:20, cx:cx+24] = 159
        strip[15:20, cx+24:cx+30] = 33
        score[15:20, cx:cx+30] = 5
    occ[32:48] = True
    mask = score > 0
    for cx in (40, 160):
        mask[4:8, cx-1:cx+3] = False
        mask[16:19, cx+24:cx+30] = False
        mask[13:19, cx-3:cx] = False
    # A neighbouring line of ink stops just short of the glove tip.
    strip[:, 71:76] = 35
    score[:, 71:76] = 7
    before = mask.copy()
    if mirror:
        actual = protect_crossings(mask[:, ::-1], score[:, ::-1], occ[::-1], strip[:, ::-1])[:, ::-1]
    else:
        actual = protect_crossings(mask, score, occ, strip)
    np.testing.assert_array_equal(mask, before)
    assert actual[before].all()
    assert actual[4:8, 39:43].all()
    assert actual[13:19, 37:40].all()
    assert actual[16:19, 64:70].all()
    assert not actual[:, 71:76].any()
    np.testing.assert_array_equal(actual[:, 120:], before[:, 120:])


def test_dark_print_with_one_highlight_cannot_supply_a_jersey():
    strip = np.full((32, 180, 3), 190, np.float32)
    score = np.full(strip.shape[:2], -5, np.float32)
    # A dark sponsor graphic can score highly and overlap the yellow rail.
    strip[:, 50:124] = 47
    score[:, 50:124] = 7
    strip[8, 76] = 186
    occ = np.zeros(180, bool)
    occ[53:74] = True
    mask = score > 0
    mask[:, 77:86] = False
    np.testing.assert_array_equal(protect_crossings(mask, score, occ, strip), mask)
