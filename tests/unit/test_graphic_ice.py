"""The ice print and the board presentation are independent surfaces."""

import time

import numpy as np
import pytest

from cleanfeed.ice import IceCleaner
from cleanfeed.pipeline import _ice_rail, build_default

from .test_ice import _rink, _sample


def _front(frame, g):
    return {"cut": False, "g": g, "dx": .1, "dy": .05, "boxes": [], "small": frame, "t": {}}


def test_ice_only_keeps_board_and_original_frame():
    frame, g = _rink()
    old = frame.copy()
    pipe = build_default(device="cpu")
    patches = IceCleaner([_sample()]).update(frame, g, 640)
    data = pipe._ice_only(g, patches, 640, 0, 0)
    result = pipe._finish_cpu(frame, {}, time.perf_counter(), (data, .91, False))
    assert result.edited and result.debug["ice_logos"] == 1
    assert result.debug["fg_strip"] is None
    assert np.array_equal(frame, old)
    assert np.array_equal(result.output[:100], old[:100])
    assert np.count_nonzero(old != result.output) > 600


def test_recover_ice_boundary_only_when_current_yellow_is_visible():
    frame, g = _rink()
    current = _front(frame, None)
    following = _front(frame, g)
    assert _ice_rail(g, current, following, 640) is None
    frame[81:85] = [5, 188, 224]
    assert _ice_rail(g, current, following, 640) is not None
    following["cut"] = True
    assert _ice_rail(g, current, following, 640) is None
    following["cut"] = False
    following["g"] = g.shifted(0, 5)
    assert _ice_rail(g, current, following, 640) is None
    following["g"] = g
    frame[81:85, :201] = 180
    assert _ice_rail(g, current, following, 640) is None


@pytest.mark.parametrize("interrupted", [False, True])
def test_ice_active_through_display_and_verified_gap(monkeypatch, interrupted):
    pipe = build_default(device="cpu", clean_glass=False)
    pipe.ice = IceCleaner([_sample()])
    frame, g = _rink()
    frame[81:85] = [5, 188, 224]
    frame[54:81] = (140, 75, 10)
    before = frame.copy()
    incoming = iter(_front(frame, geometry) for geometry in (g, g, None if interrupted else g, g))
    monkeypatch.setattr(pipe, "_front", lambda access: next(incoming))

    def graphic(*args):
        pipe.history.graphic = True
        return True

    monkeypatch.setattr(pipe.history, "preserve_graphic", graphic)
    results = list(pipe.process_stream([frame] * 4))
    assert len(results) == 4
    for source, result in results:
        assert result.edited and result.debug["ice_logos"] == 1
        assert np.array_equal(source, before)
        assert np.array_equal(result.output[:100], source[:100])
