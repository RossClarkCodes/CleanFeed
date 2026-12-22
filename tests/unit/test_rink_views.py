"""Limit repairs to the views and foreground evidence that justify them."""
import numpy as np

from cleanfeed.geometry import _end_view, _painted_bend
from cleanfeed.scorebug import _side_extent


def test_score_clock_is_not_extended_by_print_passing_under_a_double_rule():
    text = np.ones((72, 640), np.uint8)
    stable = np.ones_like(text)
    lines = np.zeros_like(text)
    lines[[41, 49], 40:184] = 1
    lines[64, 58:108] = 1
    assert _side_extent(text, stable, lines)[3] == 52
    # Real extension in the graphic, with an independent lower rule.
    lines[64, 40:184] = 1
    assert _side_extent(text, stable, lines)[3] == 67


def test_receding_walls_use_both_ends_and_require_visible_edges():
    x = np.arange(640)
    y = np.arange(360)[:, None]
    kick = 71. + np.maximum(abs(x - 320) - 110, 0) * .3
    actual = kick - (kick - 71.) * .25 - 6.
    wrong = kick - np.minimum(kick - actual, 12.)
    image = np.full((360, 640, 3), 55, np.uint8)
    assert np.array_equal(_end_view(image, x, kick, wrong), wrong)
    image[(y >= actual) & (y < kick)] = 208
    result = _end_view(image, x, kick, wrong)
    assert np.percentile(abs(actual - result), 95) < 1.6
    assert np.array_equal(_end_view(image, x, np.minimum(kick, 100.), wrong), wrong)


def test_red_cap_corrects_a_local_plate_error_on_warm_graphics():
    x = np.arange(640)
    y = np.arange(360)[:, None]
    top = 140. - x * .08
    image = np.full((360, 640, 3), 80, np.uint8)
    image[(y >= top - 4.) & (y < top)] = (58, 37, 129)
    image[(y >= top) & (y < top + 31)] = (32, 73, 172)
    bad = top.copy()
    bad[270:295] -= 9
    kick, rail = _painted_bend(image, x, bad + 31., bad)
    assert abs(top[282] - rail[282]) < 1.5
    assert abs(top[282] + 31 - kick[282]) < 1.5
    image[:] = 90
    assert np.array_equal(_painted_bend(image, x, bad + 31., bad)[1], bad)


def test_an_isolated_jump_uses_flanking_rails_within_the_current_image():
    from cleanfeed.geometry import BoardGeometry
    from cleanfeed.pipeline import _bridge_rail_spikes

    def band(y):
        return BoardGeometry(0, 1280, y, y + 10, y - 63, np.ones(1280, bool), .97)
    base = np.linspace(370., 194., 1280)
    prior = band(base)
    current = base + 7
    current[418:459] -= 44.
    bad = band(current)
    g = _bridge_rail_spikes(bad, prior, 0, 0, 1280)
    assert np.allclose(g.kick_top, base + 7)
    assert not g.evidence[437]
    assert bad.evidence[437]
    assert bad.kick_top[437] == current[437]
    # No extrapolation over a gap at the end or a large discontinuity.
    current[:120] -= 44.
    assert _bridge_rail_spikes(band(current), prior, 0, 0, 1280).kick_top[0] == current[0]
    assert _bridge_rail_spikes(bad, prior, 100, 2, 1280) is bad
