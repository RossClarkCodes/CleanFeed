"""A player at the edge of the picture must not end the boards."""
import numpy as np
import pytest

from cleanfeed.geometry import detect_board

W, H = 480, 270


def _picture(player, slope=0.):
    rng = np.random.default_rng(4)
    frame = np.full((H, W, 3), (228, 222, 216), np.uint8)
    top = np.rint(80 + slope * np.arange(W)).astype(int)
    crowd = rng.integers(30, 120, (H // 6 + 1, W // 6 + 1, 3)).repeat(6, 0).repeat(6, 1)[:H, :W]
    for x in range(W):
        frame[:top[x], x] = crowd[:top[x], x]
        frame[top[x] - 3:top[x], x] = (40, 30, 190)
        frame[top[x]:top[x] + 16, x] = (208, 211, 213)
        frame[top[x] + 16:top[x] + 20, x] = (40, 190, 220)
    left, right = player
    frame[70:125, left:right] = (150, 60, 20)
    return frame, top


@pytest.mark.parametrize("slope", [0., .02, -.02])
@pytest.mark.parametrize("player", [(452, 474), (6, 30)])
def test_boards_reach_the_edge_behind_a_player(player, slope):
    frame, top = _picture(player, slope)
    g = detect_board(frame)
    assert (g.x0, g.x1) == (0, W)
    np.testing.assert_allclose(g.board_top, top, atol=1.6)
    np.testing.assert_allclose(g.kick_top, top + 16, atol=1.6)


@pytest.mark.parametrize("player", [(446, W), (0, 30)])
def test_nothing_is_guessed_without_the_plate_behind(player):
    frame, _ = _picture(player)
    g = detect_board(frame)
    assert (g.x1 <= 448) if player[1] == W else (g.x0 >= 28)


def test_yellow_at_another_height_is_not_the_plate():
    frame, _ = _picture((452, 474))
    frame[80:101, 474:] = (208, 211, 213)
    frame[86:90, 474:] = (40, 190, 220)
    assert detect_board(frame).x1 <= 456
