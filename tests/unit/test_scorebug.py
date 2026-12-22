"""Score overlays must stay sharp as the camera pans underneath them."""

import cv2
import numpy as np
import pytest

from cleanfeed.scorebug import ScorebugTracker


def _scene(seed, position):
    image = np.random.default_rng(seed).integers(40, 120, (360, 640, 3), dtype=np.uint8)
    image[42:78] = 221
    image[78:84] = (15, 184, 235)
    image[84:] = 232
    if position == "none":
        return image
    centre = position == "centre"
    left, right = (235, 405) if centre else (32, 147)
    image[16:47, left:right] = (43, 20, 10)
    for label, row in (("AAA 2  3:47", 29), ("BBB 0   2ND", 44)):
        cv2.putText(image, label, (left + 4, row), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (245, 245, 245), 1, cv2.LINE_AA)
    if centre:
        image[16:46, 103:235] = (63, 25, 12)
        image[16:46, 405:537] = (63, 25, 12)
    else:
        image[47:65, left:right] = (137, 39, 14)
        cv2.putText(image, "EMPTY NET", (left + 12, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.flip(image, 1) if position == "right" else image


@pytest.mark.parametrize(("position", "expected"), [
    ("left", (32, 16, 147, 65)),
    ("right", (493, 16, 608, 65)),
    ("centre", (103, 16, 537, 46)),
])
def test_graphic_survives_pan_and_is_not_carried_over_cut(position, expected):
    tracker = ScorebugTracker()
    size = (1280, 720)
    assert tracker.update(_scene(0, position), size, True) == []
    (x0, y0, x1, y1), = tracker.update(_scene(1, position), size, False)
    a, b, c, d = expected
    assert x0 <= 2 * a and x1 >= 2 * c
    assert y0 <= 2 * b and y1 >= 2 * d
    assert x1 - x0 <= 2 * (c - a + 30)
    assert y1 <= 2 * (d + 7)
    assert tracker.update(_scene(2, position), size, True) == []
    tracker.reset()
    assert tracker.update(_scene(3, position), size, False) == []


def test_glass_panel_and_board_print_are_not_overlays():
    tracker = ScorebugTracker()
    for i in range(6):
        f = _scene(i, "none")
        f[14:38, 23:166] = 200
        for y in (33, 65):
            cv2.putText(f, "ARENA", (34, y), cv2.FONT_HERSHEY_SIMPLEX, .61, (10, 10, 10), 2)
        assert tracker.update(f, (960, 540), i == 0) == []


def test_stationarity_required_for_sharp_print():
    p = ScorebugTracker()
    for frame in range(5):
        moving = np.roll(_scene(frame, "left"), 7 * frame, axis=1)
        assert p.update(moving, (640, 360), frame == 0) == []


def test_box_is_scaled_outwards_for_fractional_dimensions():
    p = ScorebugTracker()
    size = (1366, 768)
    image = cv2.resize(_scene(0, "centre"), (1280, 720), interpolation=cv2.INTER_NEAREST)
    assert not p.update(image, size, True)
    (x0, y0, x1, y1), = p.update(image, size, False)
    assert 0 <= x0 <= 103 * 1366 / 640 and 537 * 1366 / 640 <= x1 <= 1366
    assert 0 <= y0 <= 16 * 768 / 360 and 46 * 768 / 360 <= y1 <= 768

