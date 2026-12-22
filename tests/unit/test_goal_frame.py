"""The goal frame is thin red paint in front of the boards. Red print is not."""
import cv2
import numpy as np

from cleanfeed.goal_frame import goal_frame

RED = (45, 35, 165)
HEIGHT = 60.


def _scene(tilt=0.):
    """A goal whose posts the network recognises, on plain board."""
    strip = np.full((32, 480, 3), 215, np.uint8)
    score = np.full((32, 480), -6., np.float32)
    rise = round(110 * tilt)
    cv2.line(strip, (200, 14), (310, 14 + rise), RED, 2)
    for x, top in ((200, 14), (310, 14 + rise)):
        strip[top:, x - 2:x + 3] = RED
        score[top + 2:, x - 3:x + 4] = 4.
    return strip, score


def test_the_middle_of_the_bar_is_kept_where_the_network_sees_board():
    strip, score = _scene()
    found = goal_frame(strip, score, HEIGHT)
    assert found[14, 200:311].all()
    assert not found[:10].any() and not found[20:, 215:295].any()


def test_a_tilted_bar_is_followed():
    strip, score = _scene(tilt=.06)
    found = goal_frame(strip, score, HEIGHT)
    assert all(found[round(14 + 7 * (x - 200) / 110), x] for x in range(200, 311, 5))


def test_a_post_the_network_missed_is_kept_with_its_bar():
    strip, score = _scene()
    score[:, 190:215] = -6
    assert goal_frame(strip, score, HEIGHT)[15:, 200].all()


def test_a_logo_behind_the_bar_does_not_hide_it():
    strip, score = _scene()
    cv2.circle(strip, (255, 8), 6, (120, 20, 200), -1)
    found = goal_frame(strip, score, HEIGHT)
    assert found[14, 200:311].all() and not found[:9].any()


def test_a_bar_low_on_the_boards_above_a_yellow_kick_plate():
    strip = np.full((32, 480, 3), 215, np.uint8)
    strip[27:30, 200:310] = RED
    strip[30:, 200:310] = (30, 110, 190)
    strip[31, 200:310] = RED
    score = np.full((32, 480), -6., np.float32)
    score[26:, 285:310] = 4
    assert goal_frame(strip, score, HEIGHT)[28, 200:310].all()


def test_red_and_orange_print_is_not_a_goal():
    ribbon, score = _scene()
    ribbon[:] = 215
    ribbon[13:18, 180:330] = RED           # horizontal ribbon
    ribbon[:, 246:264] = RED               # crossing a vertical one
    cv2.ellipse(ribbon, (255, 8), (40, 7), 0, 0, 360, RED, -1)
    score[20:, 246:264] = 4
    score[:20] = -6
    assert goal_frame(ribbon, score, HEIGHT) is None
    letters = np.full((32, 480, 3), 215, np.uint8)
    letters[4:28, 200:310] = (30, 90, 205)  # orange, with a darker rim
    letters[28:31, 200:310] = (60, 60, 150)
    letters[31] = letters[28]
    score = np.full((32, 480), -6., np.float32)
    score[26:, 200:220] = 4
    assert goal_frame(letters, score, HEIGHT) is None


def test_red_letters_beyond_the_post_are_not_part_of_the_bar():
    strip, score = _scene()
    for x in range(318, 390, 14):
        strip[6:20, x:x + 8] = RED
    found = goal_frame(strip, score, HEIGHT)
    assert found[14, 200:311].all() and not found[:, 317:].any()


def test_a_red_player_in_front_does_not_end_the_bar():
    strip, score = _scene()
    strip[2:, 240:262] = RED
    score[2:, 240:262] = 5
    found = goal_frame(strip, score, HEIGHT)
    assert found[14, 200:240].all() and found[14, 262:311].all()


def test_nothing_is_kept_without_support_from_the_network():
    strip, _ = _scene()
    assert goal_frame(strip, np.full((32, 480), -6., np.float32), HEIGHT) is None
