"""A gold uniform above the cap must not pull a replacement into the bench."""

import numpy as np

from cleanfeed.goldcap import gold_cap


def _scene():
    f = np.full((360, 640, 3), 61, np.uint8)
    f[83:86] = (10, 146, 203)
    f[86:106] = 203
    f[106:111] = (9, 160, 215)
    f[111:] = 215
    f[86:111, 310:318] = (171, 49, 32)
    f[74:83, 262:338] = (35, 149, 215)
    top = np.full(640, 85.5)
    top[263:338] = 78.0
    return f, np.arange(640, dtype=float), np.full(640, 105.5), top


def test_thin_gold_cap_under_bench_bounds_the_board_height():
    f, x, kick, top = _scene()
    fixed = gold_cap(f, x, kick, top)
    assert 85.5 <= fixed.min() <= fixed.max() < 87.0
    assert (fixed >= top).all()


def test_gold_bench_or_one_coloured_panel_is_not_a_cap():
    f, x, kick, top = _scene()
    f[83:86, 400:] = 201
    assert gold_cap(f, x, kick, top) is top
    f[83:86] = 204
    assert gold_cap(f, x, kick, top) is top


def test_continuous_yellow_ad_has_no_neutral_border():
    f, x, kick, top = _scene()
    f[86:103] = (14, 162, 220)
    assert gold_cap(f, x, kick, top) is top
