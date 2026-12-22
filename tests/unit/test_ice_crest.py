"""The neutral text guard respects the rim surrounding a team crest."""
from types import SimpleNamespace

import cv2
import numpy as np

from cleanfeed.ice import IceCleaner, paint_ice


def test_gold_crest_and_its_grey_rim_survive_adjacent_arc_cleaning():
    sample = np.full((122, 135, 3), 218, np.uint8)
    for angle in np.arange(-62, 64, 8):
        rad = np.radians(angle)
        x, y = round(170 - 142 * np.cos(rad)), round(61 + 57 * np.sin(rad))
        cv2.rectangle(sample, (x - 7, y - 2), (x + 7, y + 2), (162,) * 3, -1)
    target = IceCleaner([sample]).targets[0]
    assert target.arc and target.neutral
    scene = np.full((360, 640, 3), 218, np.uint8)
    region = scene[160:282, 200:335]
    region[:] = sample
    cv2.ellipse(region, (170, 61), (139, 54), 0, 0, 360, (161,) * 3, -1)
    cv2.ellipse(region, (170, 61), (136, 51), 0, 0, 360, (140, 186, 215), -1)
    saved = region.copy()
    geometry = SimpleNamespace(x0=0, width=640, kick_bottom=np.full(640, 115))
    patch = target.patch(scene, np.float32([[1, 0, 200], [0, 1, 160]]), geometry, 1., [])
    assert patch is not None
    paint_ice(scene, [patch])
    fill = (saved[:, :, 0] == 140).astype(np.uint8)
    protected = cv2.dilate(fill, np.ones((7, 7), np.uint8)) != 0
    assert np.array_equal(saved[protected], region[protected])
    assert np.count_nonzero(region != saved) > 400
