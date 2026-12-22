"""A short coloured margin can remain visible as a sign enters from a pan."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.glass import GlassTracker, _edge_plates, paint, panel_patch


def _scene(right, flip=False, colour=(149, 90, 52), slope=-.27):
    image = np.full((360, 640, 3), (70, 67, 68), np.uint8)
    x = np.arange(640)
    rail = 127. - .31 * x
    band = (x < right) & (x >= right - 98)
    vertical = np.arange(360)[:, None] - (88 + slope * x)
    image[band & (vertical < 0) & (vertical >= -25)] = colour
    cv2.putText(image, "PLAY", (right - 55, int(88 + slope * right - 3)), 0, .42, (229, 224, 219), 1)
    if flip:
        image, rail = cv2.flip(image, 1), rail[::-1]
    geo = BoardGeometry(0, 640, rail + 23, rail + 26, rail, np.ones(640, bool), 1.)
    return image, geo


@pytest.mark.parametrize("flip", [False, True])
def test_partial_sign_near_camera_edge_preserves_rail(flip):
    tracker = GlassTracker()
    for i in range(14):
        source, geo = _scene(17 + i, flip)
        tracks = tracker.update(source, geo, 640, -1 if flip else 1, 0)
        if i < 2:
            assert not tracks
        else:
            assert len(tracks) == 1
    output = source.copy()
    patch = panel_patch(source, tracks[0], 1., [])
    paint(output, [patch])
    assert np.array_equal(output[100:], source[100:])
    assert np.count_nonzero(output != source) > 1000


def test_edge_field_rejects_wrong_angle_and_obscured_clock():
    frame, board = _scene(44)
    assert list(_edge_plates(frame, board, 1., []))
    assert not list(_edge_plates(frame, board, 1., [(0, 0, 56, 100)]))
    frame, board = _scene(44, slope=.08)
    assert not list(_edge_plates(frame, board, 1., []))


def test_clock_does_not_get_reconstructed_with_the_glass():
    frame, board = _scene(60)
    box = [(29, 9, 160, 78)]
    frame[9:78, 29:160] = 23
    tracker = GlassTracker()
    for _ in range(12):
        tracks = tracker.update(frame, board, 640, 0, 0, box)
    assert len(tracks) == 1
    output = frame.copy()
    paint(output, [panel_patch(frame, tracks[0], 1., box)])
    assert np.array_equal(output[9:78, 29:160], frame[9:78, 29:160])
    assert np.count_nonzero(output != frame) > 500

