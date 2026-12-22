"""Texture must follow the sign and leave an entering foreground object visible."""

import cv2
import numpy as np
import pytest

from cleanfeed.glass import Panel, _Track, panel_patch


@pytest.mark.parametrize("ink", ((90, 71, 47), (170, 170, 170)))
@pytest.mark.parametrize("value,thickness", ((8, 3), (231, 10)))
def test_moving_foreground_crosses_lower_edge(ink, value, thickness):
    track = _Track(Panel(190, 304, 85, -.065, 21, True, 'blue'))
    for i in range(32):
        small = np.full((360, 640, 3), (73, 78, 74), np.uint8)
        quad = np.int32([[190, 89], [190, 68], [304, 60], [304, 81]])
        cv2.fillConvexPoly(small, quad, ink)
        cv2.putText(small, "SALE", (221, 80), 0, .43, (163, 158, 156), 1)
        moving = np.zeros(small.shape[:2], np.uint8)
        if i > 10:
            x = 202 + (i - 11) * 4
            cv2.line(moving, (x, 74), (x + 9, 116), 255, thickness)
            small[moving > 0] = value
        track.age = i + 6
        x0, y0, patch, alpha = panel_patch(small, track, 2, [])
        if i <= 10:
            continue
        projected = cv2.resize(moving, (1280, 720), interpolation=cv2.INTER_NEAREST)
        roi = projected[y0:y0 + len(patch), x0:x0 + patch.shape[1]]
        on_sign = (roi > 0) & (np.arange(len(patch))[:, None] + y0 < 163)
        assert on_sign.any()
        assert np.mean(alpha[on_sign] == 0) > .975
        assert np.count_nonzero(alpha > .95) > 6900


def test_glass_retains_uprights_while_pan_is_stationary():
    track = _Track(Panel(190, 304, 85, 0., 21, True, 'blue'))
    small = np.full((360, 640, 3), 80, np.uint8)
    small[64:85, 190:304] = (90, 71, 47)
    small[85:109, 244:246] = 167
    for i in range(16):
        track.age = i + 3
        x0, y0, patch, _ = panel_patch(small, track, 2, [])
        if i == 0:
            first = patch
    assert np.array_equal(patch, first)
    assert int(patch[150 - y0, 489 - x0, 0]) - int(patch[150 - y0, 481 - x0, 0]) > 65
