"""Boards do not grow by a quarter from one picture to the next."""
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry, plausible
from cleanfeed.pipeline import BELIEVE, build_default

N = 200


def _boards(height, kick=100.):
    one = np.ones(N)
    return BoardGeometry(0, N, one * kick, one * (kick + 4), one * (kick - height), one > 0, 1.)


@pytest.fixture
def pipe():
    p = build_default(device="cpu")
    p.reset()
    p.tall = 16.
    return p


def _height(g):
    return float(np.median(g.kick_top - g.board_top))


def test_a_leap_into_the_crowd_keeps_the_last_height(pipe):
    out = pipe._check_height(_boards(27, kick=103.), _boards(16), 0.)
    assert _height(out) == pytest.approx(16) and (out.kick_top == 103).all()


def test_a_zoom_is_followed_although_the_smoothed_boards_lag(pipe):
    last = 16.
    for height in (18.5, 21.5, 25., 28.5):
        # The smoothed boards are two pictures behind.
        assert _height(pipe._check_height(_boards(height), _boards(last), 0.)) == height
        last += 2


def test_shrinking_boards_are_accepted(pipe):
    assert _height(pipe._check_height(_boards(9), _boards(16), 0.)) == 9


def test_a_height_that_stays_is_believed_in_the_end(pipe):
    heights = [_height(pipe._check_height(_boards(27), _boards(16), 0.)) for _ in range(BELIEVE + 1)]
    assert heights[:-1] == [pytest.approx(16)] * BELIEVE and heights[-1] == 27


def test_the_kept_height_follows_the_camera(pipe):
    slope = _boards(16)
    slope.board_top[:] = slope.kick_top - np.linspace(10, 22, N)
    out = pipe._check_height(_boards(27), slope, 10.)
    np.testing.assert_allclose((out.kick_top - out.board_top)[60], (slope.kick_top - slope.board_top)[50])


def test_one_flat_measurement_does_not_block_the_recovery(pipe):
    assert _height(pipe._check_height(_boards(1), _boards(16), 0.)) == 16
    assert _height(pipe._check_height(_boards(16), _boards(1), 0.)) == 16


def _with_plate(height, plate):
    g = _boards(height)
    g.kick_bottom[:] = g.kick_top + plate
    return g


@pytest.mark.parametrize("height, plate", [(16, 4), (51, 12), (80, 37)])
def test_boards_are_much_taller_than_their_kick_plate(height, plate):
    assert plausible(_with_plate(height, plate))


@pytest.mark.parametrize("height, plate", [(17, 22), (32, 26), (9, 13), (0, 4)])
def test_a_band_as_tall_as_its_kick_plate_is_not_the_boards(height, plate):
    """Seen on yellow stripes of jerseys and inside the kick plate itself in close-ups."""
    assert not plausible(_with_plate(height, plate))
