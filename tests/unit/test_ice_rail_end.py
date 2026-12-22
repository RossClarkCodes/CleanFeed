"""An obscured kickplate endpoint must not slice through verified ice lettering."""
import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def test_red_ink_under_a_shortened_kickplate():
    tile = np.full((68, 155, 3), 211, np.uint8)
    for j in range(12):
        u, v = 8 + j * 12, 8 + j * 4
        tile[v:v + 10, u:u + 7] = (123, 108, 193)
    target = IceCleaner([tile]).targets[0]
    assert target.red_ink and target.entry_side
    frame = np.full((360, 640, 3), 211, np.uint8)
    frame[180:248, 512:] = tile[:, :128]
    cv2.circle(frame, (618, 225), 2, (23, 26, 21), -1)
    cv2.line(frame, (627, 194), (630, 244), (50, 49, 48), 1)
    frame[182:191, 604:634] = (123, 108, 193)
    before = frame.copy()
    edge = np.full(602, 182.)
    g = BoardGeometry(0, 602, edge - 4, edge, edge - 32, np.ones(602, bool), 1.)
    mat = np.float32([[1, 0, 512], [0, 1, 180]])
    patch = target.patch(frame, mat, g, 1, ())
    paint_ice(frame, [patch])
    dark = before.max(2) < 83
    assert np.array_equal(frame[dark], before[dark])
    assert np.array_equal(frame[182:191, 604:634], before[182:191, 604:634])
    assert frame[227, 634, 0] > 200

