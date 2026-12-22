"""Keep pucks and shafts intact on dense, low-chroma diagonal lettering."""

import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _tile(intensity=81, slope=3):
    tile = np.full((52, 169, 3), 208, np.uint8)
    for i in range(10):
        x, y = 8 + 15*i, 33 - slope*i
        tile[y:y+10, x:x+10] = intensity
    return tile


def test_charcoal_is_specific_to_diagonal_dark_print():
    cleaner = IceCleaner([_tile(), _tile(115), _tile(slope=0), _tile((131, 74, 72))])
    assert [bool(t.charcoal) for t in cleaner.targets] == [True, False, False, False]


def test_dithered_ink_disappears_while_native_dark_detail_stays():
    target = IceCleaner([_tile()]).targets[0]
    frame = np.full((360, 640, 3), 208, np.uint8)
    x, y = 220, 141
    frame[y:y+target.h, x:x+target.w] = target.image
    kick = np.full(1920, 310, np.float32)
    board = BoardGeometry(0, 1920, kick - 12, kick, kick - 110, np.ones(1920, bool), 1.)
    patch = target.patch(frame, np.float32([[1, 0, x], [0, 1, y]]), board, 3, ())
    assert patch is not None
    native = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    # Simulate codec noise straddling the normal dark cutoff.
    native[::2, ::2] += 4
    # A native-only stick, puck, and dark-coloured foreground detail.
    cv2.line(native, (1124, 433), (845, 568), (39, 45, 46), 4)
    cv2.circle(native, (879, 501), 6, (11, 10, 8), -1)
    cv2.circle(native, (969, 483), 5, (93, 69, 92), -1)
    original = native.copy()
    protected = cv2.dilate((native.min(axis=-1) < 70).astype(np.uint8), np.ones((5, 5), np.uint8))
    paint_ice(native, [patch])
    assert np.array_equal(native[protected > 0], original[protected > 0])
    # The first printed square contains both 81 and 85 but no foreground.
    assert native[525:549, 687:711].min() > 190
