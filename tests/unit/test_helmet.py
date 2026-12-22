"""Keep the puck carrier's white helmet when crossing printed lettering."""

import numpy as np
import pytest

from cleanfeed.crossing import white_helmets
from cleanfeed.geometry import _painted_bend


def _crossing():
    strip = np.full((32, 128, 3), (130, 80, 40), np.uint8)
    score = np.full((32, 128), -7., np.float32)
    occ = np.zeros(128, bool)
    height = np.full(128, 42., np.float32)
    strip[6:11, 65:74] = (223, 220, 220)
    strip[11:19, 64:75] = (120, 127, 149)
    score[11:19, 64:75] = -2
    strip[20:, 46:58] = 47
    score[20:, 46:58] = 7
    occ[45:59] = True
    return strip, score, occ, height


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_weak_white_helmet_above_a_leaning_shoulder(dtype):
    strip, score, occ, height = _crossing()
    mask = white_helmets(strip.astype(dtype), score, occ, height)
    assert mask[8, 69] and mask[15, 70]
    assert not mask[11, 61] and not mask[:, 80:].any()
    assert mask.dtype == bool


def test_no_helmet_when_visor_or_shoulder_evidence_is_missing():
    strip, score, occ, height = _crossing()
    assert white_helmets(strip, score, np.zeros_like(occ), height) is None
    assert white_helmets(strip, score.clip(max=0), occ, height) is None
    strip[11:19, 64:75] = (160, 120, 80)
    assert white_helmets(strip, score, occ, height) is None


def test_reject_a_red_panel_masquerading_as_the_cap():
    x = np.arange(640)
    y = np.arange(360)[:, None]
    top = 140. - x * .08
    image = np.full((360, 640, 3), 80, np.uint8)
    image[(y >= top - 4.) & (y < top + 10.)] = (58, 37, 129)
    image[(y >= top + 10.) & (y < top + 31.)] = (32, 73, 172)
    kick, rail = _painted_bend(image, x, top + 31., top)
    np.testing.assert_array_equal(rail, top)
    np.testing.assert_array_equal(kick, top + 31.)
