"""Confirm kickplate paint, reject isolated advertising and a jersey crossing."""

import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.rink_lines import find_lines, protect_paint


def _scene():
    f = np.full((360, 640, 3), 215, np.uint8)
    f[88:93] = (13, 150, 201)
    f[62:93, 90:98] = (141, 57, 21)
    f[88:93, 300:308] = (47, 52, 145)
    for d in range(80):
        f[93 + d, 90 - d // 2 : 98 - d // 2] = (201, 174, 177)
    f[93:160, 300:308] = (179, 171, 212)
    f[62:88, 500:510] = (31, 34, 185)
    return f


def _geometry(scale):
    fill = np.ones(600 * scale) * scale
    return BoardGeometry(20 * scale, 620 * scale, fill * 88, fill * 93, fill * 62, fill > 0, 1.0)


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_absolute_native_kick_positions_with_perspective_and_partial_board(scale):
    lines = find_lines(_scene(), _geometry(scale), 640 * scale)
    assert lines == [(90 * scale, 98 * scale, False), (300 * scale, 308 * scale, True)]


def test_red_sweater_and_graphic_cannot_replace_the_ice_evidence():
    f = _scene()
    f[62:94, 300:308] = (31, 34, 185)
    f[94:113, 300:308] = 30
    f[62:94, 90:98] = 120
    assert not find_lines(f, _geometry(1), 640)


def test_thin_goal_line_requires_evidence_on_board_and_ice():
    f = _scene()
    f[62:93, 450:452] = (42, 38, 171)
    assert len(find_lines(f, _geometry(1), 640)) == 2
    f[93:145, 450:452] = (172, 167, 210)
    assert (450, 452, True) in find_lines(f, _geometry(1), 640)


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_keep_real_paint_but_leave_board_blank_above_a_red_tick(scale):
    g = _geometry(scale)
    anchors = find_lines(_scene(), g, 640 * scale)
    strip = np.full((32, g.width, 3), 187, np.float32)
    mask = np.zeros(strip.shape[:2], bool)
    protected = np.zeros_like(mask)
    # A slightly tilted blue line, an unrelated letter above centre,
    # and an existing part of a player overlapping the blue.
    for row in range(32):
        x = 70 * scale + (31 - row) * scale // 18
        strip[row, x : x + 8 * scale] = (143, 41, 25)
    strip[8:24, 280 * scale : 288 * scale] = (30, 25, 160)
    strip[10:15, 69 * scale : 76 * scale] = 32
    mask[10:15, 64 * scale : 76 * scale] = True
    original = mask.copy()
    protect_paint(strip, mask, protected, anchors, g)
    assert mask[original].all()
    assert protected[:, 71 * scale : 78 * scale].all()
    assert not mask[:, 90 * scale :].any()
    strip[:, 280 * scale : 288 * scale] = (30, 25, 160)
    protect_paint(strip, mask, protected, anchors, g)
    assert protected[:, 280 * scale : 288 * scale].all()
    assert np.array_equal(mask, original | protected)


def test_no_restoration_of_broad_coloured_board_or_unrelated_ink():
    g = _geometry(2)
    strip = np.full((32, g.width, 3), 182, np.uint8)
    strip[:, 75:219] = (171, 41, 28)
    strip[:, 568:570] = (31, 41, 140)
    mask = np.zeros(strip.shape[:2], bool)
    protected = np.zeros_like(mask)
    protect_paint(strip, mask, protected, find_lines(_scene(), g, 1280), g)
    assert not mask.any() and not protected.any()


def test_orange_ad_at_a_real_red_line_is_still_removed():
    g = _geometry(2)
    strip = np.full((32, g.width, 3), 190, np.float32)
    strip[:, 560:576] = (19, 70, 171)
    mask = np.zeros(strip.shape[:2], bool)
    protect_paint(strip, mask, mask.copy(), find_lines(_scene(), g, 1280), g)
    assert not mask.any()
    strip[:, 560:576] = (22, 39, 160)
    strip[:, 545:554] = (28, 40, 160)
    strip[:, 582:600] = (29, 42, 165)
    protect_paint(strip, mask, mask.copy(), find_lines(_scene(), g, 1280), g)
    assert not mask.any()
