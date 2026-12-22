"""Independent tabletop fixtures for the two rail boundaries around a bend."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import detect_board

YELLOW = (16, 195, 230)


def curved_rink(*, cap=False, tip=True):
    """Visible white boards turn a little farther than the visible kick plate."""
    y, x = np.ogrid[:360, :640]
    rail = 82 + np.rint(.00113 * np.maximum(x - 363, 0) ** 2).astype(int)[0]
    kick = rail + 24 + ((rail - 82) * .13).astype(int)
    end = 615 if tip else 603
    frame = np.full((360, 640, 3), 58, np.uint8)
    frame[(x < 603) & (y >= kick + 6)] = 220
    frame[(x < end) & (y >= rail) & (y < kick)] = (215, 214, 213)
    frame[(x < 603) & (y >= kick) & (y < kick + 6)] = YELLOW
    if cap:
        # The upper yellow line is the longest unbroken component. Jerseys
        # touch both strips. Two dark posts interrupt the lower yellow.
        frame[(x < end) & (y < rail) & (y >= rail - 4)] = YELLOW
        frame[60:80, 76:97] = YELLOW
        frame[56:80, 99:131] = YELLOW
        frame[96:121, 225:244] = YELLOW
        frame[96:121, 348:368] = YELLOW
        frame[100:120, 110:118] = 45
        frame[100:120, 251:267] = 45
    return cv2.GaussianBlur(frame, (3, 3), 0), rail, kick


@pytest.mark.parametrize("mirror", [False, True])
def test_corner_follows_visible_rail_without_claiming_kick_evidence(mirror):
    frame, rail, kick = curved_rink()
    if mirror:
        frame, rail, kick = cv2.flip(frame, 1), rail[::-1], kick[::-1]
    g = detect_board(frame)
    assert g is not None and g.confidence > .55
    assert 612 <= g.width <= 616
    assert not (g.evidence[:7] if mirror else g.evidence[-7:]).any()
    x = slice(g.x0, g.x1)
    assert np.max(np.abs(g.board_top - (rail[x] - .5))) < 2
    assert np.max(np.abs(g.kick_top - (kick[x] - .5))) < 2.5


def test_no_extension_where_the_rail_ends():
    g = detect_board(curved_rink(tip=False)[0])
    assert g is not None
    assert 602 <= g.x1 <= 604


def test_yellow_cap_and_jerseys_do_not_replace_the_kick_plate():
    frame, rail, kick = curved_rink(cap=True)
    g = detect_board(frame)
    assert g is not None and g.width >= 600
    x = slice(g.x0, g.x1)
    assert np.max(np.abs(g.kick_top - (kick[x] - .5))) < 2
    assert np.max(np.abs(g.board_top - (rail[x] - .5))) < 2.5
