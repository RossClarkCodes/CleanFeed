"""Low-angle replay safety and isolated print detection."""
from types import SimpleNamespace

import cv2
import numpy as np

from cleanfeed.badge import clear_badge
from cleanfeed.whip import protect_pan


def _board(height=120):
    return SimpleNamespace(kick_top=np.full(480, 380), board_top=np.full(480, 380 - height))


def _body():
    mask = np.zeros((32, 480), bool)
    mask[:, 280:375] = True
    score = np.full((32, 480), -9., np.float32)
    score[mask] = 6.
    score[8:16, 230:280] = .5
    occ = np.zeros(480, bool)
    occ[285:360] = True
    pixels = np.full((32, 480, 3), 200, np.uint8)
    pixels[:, 280:375] = 45
    pixels[8:16, 230:280] = 120
    return mask, score, occ, pixels


def test_fast_pan_reconnects_glove_only_near_anchor():
    mask, score, occ, strip = _body()
    changed = protect_pan(mask, score, occ, strip, _board(), -48, 1920)
    assert changed[12, 268] and not changed[12, 231]
    assert not changed[6, 268]
    assert changed[mask].all()
    assert not mask[12, 268]


def test_fast_pan_needs_body_kickplate_and_scale():
    mask, score, occ, strip = _body()
    assert protect_pan(mask, score, occ, strip, _board(), 6, 1920) is mask
    assert protect_pan(mask, score, occ, strip, _board(55), 52, 1920) is mask
    assert protect_pan(mask, score, np.zeros_like(occ), strip, _board(), 52, 1920) is mask
    score[:, 280:] = 1.
    assert protect_pan(mask, score, occ, strip, _board(), 52, 1920) is mask


def _print():
    strip = np.full((32, 480, 3), 196, np.uint8)
    cv2.fillConvexPoly(strip, np.array([[80, 6], [152, 6], [116, 26]], np.int32), (48, 30, 163))
    strip[5:9, 108:122] = (53, 142, 70)
    return strip


def test_tapered_print_must_preserve_guards():
    mask = np.ones((32, 480), bool)
    protected = np.zeros_like(mask)
    protected[12:14, 111:116] = True
    result = clear_badge(mask, _print(), _board(), protected, 1920)
    assert result[protected].all()
    assert not result[16, 116]
    assert result[:, :70].all() and result[:, 162:].all()
    assert mask.all()


def test_unqualified_or_occluded_shape_cannot_override_a_mask():
    mask = np.ones((32, 480), bool)
    strip = _print()
    assert clear_badge(mask, strip, _board(56), None, 1920) is mask
    strip[5:9, 108:122] = (48, 30, 163)
    assert clear_badge(mask, strip, _board(), None, 1920) is mask
    strip = _print()
    strip[12:15, 96:134] = 23
    assert clear_badge(mask, strip, _board(), None, 1920) is mask
    strip = _print()
    strip[12:26, 80:153] = (48, 30, 163)
    assert clear_badge(mask, strip, _board(), None, 1920) is mask


def test_pan_bridges_a_narrow_gap_in_the_recovered_glove():
    mask, score, occ, strip = _body()
    score[8:16, 265:269] = -2.
    restored = protect_pan(mask, score, occ, strip, _board(), -48, 1920)
    assert restored[10:14, 265:269].all()
    assert not restored[3:6, 265:269].any()
