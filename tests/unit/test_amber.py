"""Local rail repair under a warm ad must not move the far end of the rink."""
from dataclasses import replace

import numpy as np
import pytest

from cleanfeed import amber
from cleanfeed.geometry import BoardGeometry


def _merged():
    image = np.full((360, 640, 3), 192, np.uint8)
    image[160:182, 188:320] = (22, 125, 224)
    image[182:188] = (38, 188, 212)
    image[188:] = 215
    return image


def _geometry():
    y = np.full(640, 170.)
    return BoardGeometry(0, 640, y, y + 6, y - 24, np.ones(640, bool), .96)


def test_separate_amber_ink_preserves_the_narrow_kickplate():
    mask = amber._amber(_merged())
    assert mask[172, 207]
    assert not mask[182:188].any()


@pytest.mark.parametrize("case", ["solid", "dark", "isolated"])
def test_no_retry_without_a_distinct_lower_rail_on_visible_ice(case):
    image = _merged()
    if case == "solid":
        image[182:188] = (22, 125, 224)
    elif case == "dark":
        image[188:] = 52
    else:
        image[160:182, 196:320] = 191
    assert amber._amber(image) is None


def test_limit_global_refit_to_damaged_section(monkeypatch):
    first = _geometry()
    candidate = replace(first, kick_top=first.kick_top + 12, kick_bottom=first.kick_bottom + 12,
                        board_top=first.board_top + 12, evidence=np.zeros(640, bool))

    def retry(frame, width, small, search):
        assert search[172, 200] == 0 and search[184, 200] == 255
        return candidate

    monkeypatch.setattr(amber, "detect_board", retry)
    new = amber.separate_amber(first, _merged(), 640)
    for field in ("kick_top", "kick_bottom", "board_top", "evidence"):
        np.testing.assert_array_equal(getattr(new, field)[:110], getattr(first, field)[:110])
        np.testing.assert_array_equal(getattr(new, field)[400:], getattr(first, field)[400:])
        np.testing.assert_array_equal(getattr(new, field)[215:275], getattr(candidate, field)[215:275])


def test_no_change_for_ambiguous_or_displaced_fit(monkeypatch):
    first = _geometry()
    for candidate in (None, replace(first, confidence=.51), replace(first, x0=7), first):
        monkeypatch.setattr(amber, "detect_board", lambda *args, result=candidate, **kwargs: result)
        assert amber.separate_amber(first, _merged(), 640) is first
