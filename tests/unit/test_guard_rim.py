"""On a distant board the rim of print around a player goes, and a stick keeps its edge."""
from types import SimpleNamespace

import numpy as np

from cleanfeed.guard import ForegroundGuard

ROWS, WIDTH = 32, 480
RED, BLUE, WHITE = (30, 30, 185), (170, 70, 40), (225, 225, 225)
PLAYER = slice(200, 222)
UNSURE = -2.3               # the network keeps this, but does not call it a player


def _run(last, score, print_=None):
    """Seven pictures of plain print, then ``last`` with its network score."""
    guard = ForegroundGuard()
    guard.context = None
    # These pictures exist as strips only. See the rules without the final outline.
    guard.outline = lambda access, g, seen, score, mask, height: (mask.astype(bool), None)
    g = SimpleNamespace(x0=0, width=WIDTH, board_top=np.full(WIDTH, 100.), kick_top=np.full(WIDTH, 116.),
                        kick_bottom=np.full(WIDTH, 119.))
    access = SimpleNamespace(width=WIDTH, height=270)
    print_ = _print() if print_ is None else print_
    frames = [(print_, np.full((ROWS, WIDTH), -6., np.float32))] * 7 + [(last, score)]
    for strip, value in frames:
        guard._predict = lambda *_, strip=strip, value=value: (strip.astype(np.float32), value.copy())
        _, mask = guard.update(access, g, 0., np.zeros(WIDTH, bool))
    return mask


def _print(colour=RED):
    strip = np.full((ROWS, WIDTH, 3), 210, np.uint8)
    strip[3:29, 120:320] = colour
    return strip


def _player(jersey=BLUE):
    strip, score = _print(), np.full((ROWS, WIDTH), -6., np.float32)
    strip[2:, PLAYER] = jersey
    score[2:, PLAYER] = 5.
    score[2:, 222:227] = UNSURE
    return strip, score


def test_known_print_beside_a_player_is_board():
    mask = _run(*_player())
    assert mask[4:, PLAYER].all()
    assert not mask[8:24, 224:227].any()


def test_a_trace_of_the_player_is_kept():
    # A light jersey, so that the trace cannot pass for black equipment.
    strip, score = _player(WHITE)
    strip[2:, 222:226] = np.rint(.96 * np.array(RED) + .04 * np.array(WHITE)).astype(np.uint8)
    assert _run(strip, score)[8:24, 222:226].all()


def test_a_trace_of_black_equipment_is_kept():
    strip, score = _player()
    strip[2:, 222:226] = np.rint(.965 * np.array(RED) + .035 * np.array((24, 24, 24))).astype(np.uint8)
    assert _run(strip, score)[8:24, 222:226].all()


def test_print_beside_a_thin_stick_is_kept():
    strip, score = _player()
    strip[14:16, 230:262] = 225
    score[14:16, 230:262] = 4.
    score[12:18, 230:262] = np.maximum(score[12:18, 230:262], UNSURE)
    mask = _run(strip, score)
    assert mask[12:18, 232:260].all()


def test_a_black_jersey_before_black_print_is_kept():
    """The picture equals the print there, so it takes a clear background score."""
    black = _print((40, 40, 40))
    score = np.full((ROWS, WIDTH), -8., np.float32)
    score[22:, PLAYER] = 5.             # only the legs are recognised
    score[6:22, PLAYER] = -5.
    guard_input = black.copy()
    guard_input[22:, PLAYER] = BLUE
    mask = _run(guard_input, score, black)
    assert mask[24:, PLAYER].all()
    assert _released(guard_input, score, black)[6:20, 130:190].all()
    assert not _released(guard_input, score, black)[6:20, PLAYER].any()


def _released(strip, score, print_):
    seen = {}
    original = ForegroundGuard._settled

    def spy(*args):
        seen["settled"] = original(*args)
        return seen["settled"]

    ForegroundGuard._settled = staticmethod(spy)
    try:
        _run(strip, score, print_)
    finally:
        ForegroundGuard._settled = staticmethod(original)
    return seen["settled"]
