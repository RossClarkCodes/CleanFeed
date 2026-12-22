"""A reflection crossing a tracked ad must leave the neighbouring lettering hidden."""

import cv2
import numpy as np

from cleanfeed.ice import IceCleaner, paint_ice

from .test_ice import _rink, _sample


def test_spotlight_does_not_expose_surrounding_print():
    frame, g = _rink()
    cleaner = IceCleaner([_sample()])
    for _ in range(12):
        assert cleaner.update(frame, g, 640)
    target = cleaner.targets[0]
    light = frame.copy()
    cv2.ellipse(light, (154, 133), (16, 8), 0, 0, 360, (255, 255, 255), -1)
    white = light.min(2) > 248
    ring = (cv2.dilate(white.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~white
    letters = ring & (frame[:, :, 1] < 160)
    assert letters.sum() > 35
    patch = target.patch(light, target.matrix, g, 1, ())
    assert patch is not None
    paint_ice(light, [patch])
    assert np.all(light[white] == 255)
    assert np.mean(light[:, :, 1][letters] > 195) > .90


def test_dark_stick_is_safe_beside_the_light():
    frame, g = _rink()
    cleaner = IceCleaner([_sample()])
    for _ in range(12):
        cleaner.update(frame, g, 640)
    cv2.ellipse(frame, (154, 133), (16, 8), 0, 0, 360, (255, 255, 255), -1)
    cv2.line(frame, (136, 139), (186, 134), (9, 11, 18), 2)
    before = frame.copy()
    target = cleaner.targets[0]
    patch = target.patch(frame, target.matrix, g, 1, ())
    assert patch is not None
    paint_ice(frame, [patch])
    keep = before.max(2) < 50
    assert np.array_equal(before[keep], frame[keep])
