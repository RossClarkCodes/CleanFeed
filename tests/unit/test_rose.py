"""A stacked near-side ad is eligible only with a colour pair behind glass."""
from types import SimpleNamespace

import cv2
import numpy as np

from cleanfeed.ice import paint_ice
from cleanfeed.rose import rose_patch, rose_reference


def _scene():
    image = np.full((360, 640, 3), 212, np.uint8)
    cv2.ellipse(image, (320, 300), (23, 9), 0, 0, 360, (115, 202, 214), -1)
    cv2.putText(image, "Hiller", (282, 321), 0, .7, (153, 137, 201), 2, cv2.LINE_AA)
    geo = SimpleNamespace(width=640, x0=0, kick_bottom=np.full(640, 145.))
    return image, geo


def _patch(image, geo, boxes=()):
    return rose_patch(SimpleNamespace(), image, geo, 1., boxes)


def test_rose_requires_a_paired_print_and_posts():
    image, geo = _scene()
    tile = image[284:330, 268:372]
    assert rose_reference(tile)
    assert _patch(image, geo) is None
    image[:, 332:337] = 54
    image[284:310] = 212
    assert not rose_reference(tile)
    assert _patch(image, geo) is None


def test_rose_keeps_glass_and_a_crossing_stick():
    image, geo = _scene()
    image[:, 335:339] = 54
    cv2.line(image, (288, 298), (329, 332), (38,) * 3, 2)
    original = image.copy()
    patch = _patch(image, geo)
    assert patch is not None
    paint_ice(image, [patch])
    blocked = original.max(axis=2) < 100
    assert np.array_equal(image[blocked], original[blocked])
    assert np.count_nonzero(image != original) > 470


def test_rose_respects_graphics_and_board_limits():
    image, geo = _scene()
    image[:, 335:339] = 54
    assert _patch(image, geo, [(290, 275, 540, 356)]) is None
    geo.kick_bottom.fill(303)
    assert _patch(image, geo) is None
