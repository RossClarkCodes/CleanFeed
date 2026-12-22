"""A curved graphic overlaps only part of a white panel."""

import numpy as np

from cleanfeed.glass import Panel, _Track, paint, panel_patch


def test_wide_score_trim_follows_the_ribbon_without_losing_colour():
    sign = _Track(Panel(509, 599, 66, .21, 24), age=18)
    image = np.full((360, 640, 3), 64, np.uint8)
    x = np.arange(640)
    y = np.arange(360)[:, None]
    face = (x >= 509) & (x <= 599) & (y < sign.panel.base(x)) & (y >= sign.panel.base(x) - 24)
    image[face] = 174
    boundary = 536 - np.maximum(y - 32, 0) ** 2 // 14
    strip = (y >= 12) & (y < 46) & (x >= 100) & (x < boundary)
    image[strip] = (171, 67, 9)
    image[strip & ((x >= boundary - 6) | (y >= 44))] = (15, 145, 201)
    before = image.copy()
    patch = panel_patch(image, sign, 1., [(96, 9, 544, 51)])
    paint(image, [patch])
    assert np.array_equal(image[strip], before[strip])
    assert np.all(image[42:45, 537:544] < 90)

