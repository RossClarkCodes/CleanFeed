"""Transient cap fit and clock regression cases for a broadcast zoom."""

import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.pipeline import _recover_rail
from cleanfeed.scorebug import ScorebugTracker


def _board(height):
    kick = np.full(640, 120.)
    return BoardGeometry(0, 640, kick, kick + 6, kick - height, np.ones(640, bool), 1.)


@pytest.mark.parametrize("edge, dx, recover", [(True, 1, True), (False, 1, False), (True, 32, False)])
def test_collapse_requires_current_rail_and_slow_pan(edge, dx, recover):
    image = np.full((360, 640, 3), 58 if edge else 215, np.uint8)
    image[90:120] = 215
    image[120:126] = (11, 182, 219)
    image[126:] = 233
    # Partly aligned black type across the face.
    image[104:109, ::3] = 20
    narrow = _board(11)
    result = _recover_rail(narrow, _board(30), image, 640, dx, 0.)
    if recover:
        np.testing.assert_allclose(result.board_top, 90., atol=1.)
    else:
        assert result is narrow


def test_low_border_of_tall_clock_is_not_ignored():
    image = np.full((360, 640, 3), 40, np.uint8)
    # Sparse sharp white type on two rows, with only one extended border.
    image[23:30, 34:141:3] = 230
    image[36:53, 34:141:3] = 230
    image[56:, 30:146] = 202
    tracker = ScorebugTracker()
    assert not tracker.update(image, (640, 360), True)
    (x0, y0, x1, y1), = tracker.update(image, (640, 360), False)
    assert x0 <= 30 and y0 <= 23 and x1 >= 146 and y1 >= 56
