"""A goal post runs through the kick plate down to the ice. Print never does."""
import numpy as np

from cleanfeed.frames import CpuFrame
from cleanfeed.geometry import BoardGeometry
from cleanfeed.goal_frame import goal_posts
from cleanfeed.outline import exact

W, H, TOP, KICK, ICE = 120, 70, 24, 40, 44
RED, PURPLE, YELLOW, WHITE = (40, 35, 200), (120, 30, 110), (40, 190, 225), (225, 222, 218)


def _picture():
    x = np.arange(W)
    frame = np.full((H, W, 3), WHITE, np.uint8)
    frame[:TOP] = 90
    frame[TOP:KICK] = PURPLE
    frame[KICK:ICE] = YELLOW
    n = np.ones(W)
    return frame, BoardGeometry(0, W, n * KICK, n * ICE, n * TOP, np.ones(len(x), bool), 1.)


def _kept(frame, g):
    strip, y, _ = exact(CpuFrame(frame), g)
    kept = goal_posts(CpuFrame(frame), g, strip)
    out = np.zeros((H, W), bool)
    if kept is not None:
        out[y[kept], np.broadcast_to(np.arange(W), y.shape)[kept]] = True
    return out


def test_post_and_the_bar_up_to_a_player_are_kept():
    frame, g = _picture()
    goal = np.zeros((H, W), bool)
    goal[28:52, 40:43] = goal[28:31, 40:56] = True     # the bar disappears behind a player
    frame[goal] = RED
    frame[26:52, 56:66] = (30, 30, 30)
    kept = _kept(frame, g)
    assert kept[goal & (np.arange(H)[:, None] < KICK)].all()
    # One soft pixel around the paint, nothing more.
    assert not kept[TOP:KICK, :39].any() and not kept[32:KICK, 45:55].any() and not kept[TOP:27].any()


def test_red_print_above_the_kick_plate_is_not_a_post():
    frame, g = _picture()
    frame[26:KICK, 40:43] = RED
    assert not _kept(frame, g).any()


def test_red_panel_with_a_red_stocking_below_is_not_a_post():
    frame, g = _picture()
    frame[TOP:KICK, 20:100] = RED
    frame[36:54, 50:56] = RED
    assert not _kept(frame, g).any()


def test_red_letters_beside_the_post_are_not_part_of_the_goal():
    frame, g = _picture()
    frame[28:52, 40:43] = frame[28:31, 40:70] = RED
    frame[26:38, 20:24] = frame[33:38, 50:60] = RED
    kept = _kept(frame, g)
    assert kept[28:KICK, 40:43].all() and kept[28:31, 40:70].all()
    assert not kept[:, 18:26].any() and not kept[34:, 48:62].any()
