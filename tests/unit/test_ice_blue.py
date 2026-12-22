"""Blue print should not turn into vertical slivers at a post."""
import cv2
import numpy as np

from cleanfeed import ice
from cleanfeed.geometry import BoardGeometry


def _scene(colour):
    tile = np.full((55, 145, 3), 228, np.uint8)
    cv2.putText(tile, "RINK", (12, 43), 0, 1.5, colour, 5, cv2.LINE_AA)
    f = np.full((360, 640, 3), 228, np.uint8)
    f[193:248, 241:386] = tile
    y = np.full(640, 100.)
    board = BoardGeometry(0, 640, y - 4, y, y - 27, np.ones(640, bool), 1.)
    return ice.IceCleaner([tile]), f, board


def test_pale_blue_strokes_survive_false_post_detection(monkeypatch):
    cleaner, f, board = _scene((202, 174, 154))
    assert cleaner.targets[0].blue_ink
    monkeypatch.setattr(ice, "_glass_posts", lambda image, x, y, shape: np.full(shape, 255, np.uint8))
    assert cleaner.update(f, board, 640)
    # Occluding glass seam, player, blade, puck and unrelated rink marking.
    f[115:295, 273:275] = 112
    f[213:233, 309:314] = (63, 87, 201)
    cv2.line(f, (283, 212), (309, 241), (72, 72, 77), 2)
    cv2.circle(f, (266, 225), 2, (35, 36, 32), -1)
    cv2.line(f, (238, 242), (389, 242), (129, 134, 169), 1)
    keep = f.min(2) <= 112
    keep[242] = True
    old = f.copy()
    ice.paint_ice(f, cleaner.update(f, board, 640))
    assert np.array_equal(f[keep], old[keep])
    assert np.count_nonzero(f != old) > 1000


def test_no_relaxation_for_dark_or_grey_lettering():
    for colour in [(169, 90, 60), (161, 163, 164), (158, 142, 195)]:
        cleaner, _, _ = _scene(colour)
        assert not cleaner.targets[0].blue_ink

