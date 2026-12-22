"""Local corner refinement must never erase a post to clean a printed letter."""
import numpy as np
import pytest

from cleanfeed.fringe import refine
from cleanfeed.geometry import BoardGeometry


def _board(slope=.28, height=45):
    top = np.arange(340) * slope + 100
    kick = top + height
    occ = np.zeros(top.size, bool)
    geometry = BoardGeometry(0, top.size, kick, kick + 8, top, ~occ, 1.)
    strip = np.full((32, top.size, 3), 186., np.float32)
    mask = np.zeros(strip.shape[:2], bool)
    return strip, mask, geometry, occ


@pytest.mark.parametrize("side", [-1, 1])
def test_remove_matching_ink_around_slanted_glass_post(side):
    strip, mask, geometry, occ = _board(slope=side * .28)
    # Supported repeat print, with a narrow gray post crossing the last word.
    for x in (30, 90, 140, 255):
        strip[7:21, x:x + 14] = (84, 52, 47)
    post = np.arange(32)[:, None], 262 + np.rint(np.linspace(2, -2, 32)).astype(int)[:, None] * side + np.arange(-1, 2)
    strip[post] = (111, 108, 108)
    mask[:, 247:278] = True
    occ[259:266] = True
    before = mask.copy()
    out = refine(strip, mask, geometry, occ)
    assert out[post].all()
    assert not out[9:18, 255:257].any()
    assert np.array_equal(mask, before)
    assert not out[~mask].any()


def test_uniform_panel_spill_but_keep_dark_puck_stick_and_player():
    strip, mask, geometry, occ = _board()
    strip[:, 60:290] = (75, 95, 46)
    mask[:, 120:142] = True
    strip[13:16, 125:133] = 22
    strip[:, 136:138] = 29
    mask[:, 180:209] = True
    occ[181:207] = True
    out = refine(strip, mask, geometry, occ)
    assert not out[6, 123]
    assert out[12:17, 124:134].all()
    assert out[:, 135:139].all()
    assert out[:, 180:209].all()


@pytest.mark.parametrize(("slope", "height"), [(0., 50), (.32, 16)])
def test_no_change_on_straight_or_distant_boards(slope, height):
    strip, mask, geometry, occ = _board(slope, height)
    strip[:, 60:290] = (75, 95, 46)
    mask[:, 120:142] = True
    assert np.array_equal(refine(strip, mask, geometry, occ), mask)


def test_no_removal_without_matching_colour_elsewhere():
    strip, mask, geometry, occ = _board()
    strip[:, 260:263] = 103
    strip[11:22, 254:258] = (18, 32, 171)
    mask[:, 251:267] = True
    assert np.array_equal(refine(strip, mask, geometry, occ), mask)
