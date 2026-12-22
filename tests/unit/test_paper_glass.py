"""A bright panel can grow as the camera zooms beneath a score banner."""

import numpy as np

from cleanfeed.glass import Panel, _Track, paint, panel_patch


def test_large_clock_rule_leaves_no_white_stripe_or_damaged_badge():
    sign = _Track(Panel(369, 468, 70, .21, 24), age=18)
    image = np.full((360, 640, 3), 64, np.uint8)
    x = np.arange(640)
    y = np.arange(360)[:, None]
    face = (x >= 369) & (x <= 468) & (y < sign.panel.base(x)) & (y >= sign.panel.base(x) - 24)
    image[face] = 174
    image[12:46, 100:540] = (15, 145, 201)
    image[38:47, 365:384] = (136, 79, 24)
    before = image.copy()
    patch = panel_patch(image, sign, 1., [(96, 9, 544, 51)])
    paint(image, [patch])
    assert np.array_equal(image[:46], before[:46])
    assert np.array_equal(image[38:47, 365:384], before[38:47, 365:384])
    assert np.all(image[46, 389:410] < 90)


def test_white_panel_can_grow_during_camera_zoom():
    sign = _Track(Panel(412, 492, 82, 0, 23), age=21)
    image = np.full((360, 640, 3), 64, np.uint8)
    image[56:82, 412:492] = 173
    paint(image, [panel_patch(image, sign, 1., [])])
    assert np.all(image[56:81, 413:491] < 90)
    assert np.all(image[83:] == 64)

