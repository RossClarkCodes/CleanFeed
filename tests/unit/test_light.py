"""Arena light on the boards, measured in the gaps and in the print."""
import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.light import board_light
from cleanfeed.reconstruct import STRIP_ROWS, BoardModel

WIDTH = 480
WHITE = np.array([205., 210., 213.], np.float32)
INKS = [(40, 40, 200), (190, 90, 20), (60, 170, 60), (30, 200, 240)]


def _light(period=170., size=.05):
    x = np.arange(WIDTH, dtype=np.float32)
    down = np.linspace(1.02, .97, STRIP_ROWS, dtype=np.float32)[:, None, None]
    return down * (1 + size * np.sin(2 * np.pi * x / period))[None, :, None]


def _boards(light, inks=INKS, gap=24, blur=0):
    ink = np.broadcast_to(WHITE, (STRIP_ROWS, WIDTH, 3)).astype(np.float32).copy()
    each = WIDTH // len(inks)
    for i, colour in enumerate(inks):
        left, right = i * each + gap, (i + 1) * each
        ink[2:14, left:right] = colour
        for x in range(left + 20, right - 20, 9):
            ink[5:11, x:x + 4] = 245
    if blur:
        ink = cv2.blur(ink, (blur, 1))
    rng = np.random.default_rng(1)
    return (ink * light + rng.normal(0, .8, (STRIP_ROWS, WIDTH, 1))).astype(np.float32)


def _geometry():
    zero = np.zeros(WIDTH, np.float32)
    return BoardGeometry(0, WIDTH, zero + 16, zero + 21, zero, np.ones(WIDTH, bool), 1.)


def _error(field, light):
    return np.abs(field - WHITE * light)[2:14].max(2)


def test_light_is_followed_underneath_the_print():
    light = _light()
    found = board_light(_boards(light))
    even = _error(np.broadcast_to(WHITE, found.shape), light)
    assert even.mean() > 6
    assert _error(found, light).mean() < .3 * even.mean()
    assert _error(found, light).max() < .5 * even.max()


@pytest.mark.parametrize("blur", [9, 21, 31])
def test_the_soft_edge_of_a_panel_is_not_a_shadow(blur):
    light = _light(size=0.)
    found = board_light(_boards(light, [(25, 25, 25), (40, 40, 200), (25, 25, 25)], gap=60, blur=blur))
    assert _error(found, light).max() < 6


def test_players_do_not_light_the_board():
    light = _light()
    strip, keep = _boards(light), np.zeros((32, WIDTH), bool)
    keep[4:, 100:140] = keep[:, 300:330] = True
    strip[2:, 100:140], strip[:, 300:330] = 236, (90, 60, 50)
    assert _error(board_light(strip, keep), light).mean() < 2


def test_no_estimate_without_bare_board():
    assert board_light(np.full((STRIP_ROWS, WIDTH, 3), (30, 40, 200), np.float32)) is None


def test_a_whip_pan_carries_the_light_along():
    light, model = _light(), BoardModel()
    strip = _boards(light)
    first = model.update(strip, _geometry(), strip=strip)
    smear = cv2.blur(strip, (61, 1))
    moved = model.update(smear, _geometry(), strip=smear, shift_x=60.)
    np.testing.assert_allclose(moved[:, 60:], first[:, :-60], atol=.01)
    # Board that came into view meanwhile is measured as soon as the camera slows down.
    model.update(strip, _geometry(), strip=strip)
    assert _error(model.field, light)[:, :50].mean() < 2


def test_the_surface_is_steady_while_the_camera_moves():
    light = _light()
    wide = np.concatenate([light, light], axis=1)
    model, last = BoardModel(), None
    for shift in range(0, 60, 3):
        strip = _boards(wide[:, shift:shift + WIDTH])
        field = model.update(strip, _geometry(), strip=strip, shift_x=-3. if shift else 0.)
        if last is not None:
            assert np.abs(field[:, :-3] - last[:, 3:]).max() <= .76
        last = field.copy()
