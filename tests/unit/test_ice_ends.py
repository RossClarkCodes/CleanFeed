"""Rink markings and glass details crossing confirmed end-ice sponsor prints."""

import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _rail(y):
    return BoardGeometry(0, len(y), y - 4, y, y - 28, np.ones(len(y), bool), 1.)


def _diagonal():
    ref = np.full((64, 144, 3), 220, np.uint8)
    cv2.putText(ref, "ICEBOX", (8, 22), 0, .95, (112, 111, 116), 3, cv2.LINE_AA)
    ref = cv2.warpAffine(ref, np.float32([[1, 0, 0], [.27, 1, 0]]), (144, 64), borderValue=(220,) * 3)
    image = np.full((360, 640, 3), 220, np.uint8)
    image[110:174, 200:344] = ref
    return ref, image


def test_diagonal_print_stays_below_sloped_rail_at_native_resolution():
    tile, frame = _diagonal()
    cleaner = IceCleaner([tile])
    edge = np.maximum(80, 104 + .27 * (np.arange(640) - 200))
    above = np.arange(360)[:, None] <= edge
    frame[above] = [38, 172, 205]
    frame[np.arange(360)[:, None] < edge - 4] = [105, 90, 95]
    native = cv2.resize(frame, (1280, 720))
    board = _rail(np.repeat(edge, 2) * 2)
    patches = cleaner.update(frame, board, 1280)
    assert len(patches) == 1
    before = native.copy()
    paint_ice(native, patches)
    at_rail = np.arange(720)[:, None] < board.kick_bottom + 3
    assert np.array_equal(native[at_rail], before[at_rail])
    assert np.count_nonzero(native != before) > 5000
    cleaner.reset()
    assert not cleaner.update(np.full_like(frame, 220), board, 1280)


def test_monochrome_print_does_not_cover_crease_or_goal_line():
    tile, frame = _diagonal()
    cleaner = IceCleaner([tile])
    board = _rail(np.full(640, 80.))
    assert cleaner.update(frame, board, 640)
    cv2.line(frame, (188, 128), (365, 161), (192, 185, 216), 1)
    cv2.circle(frame, (316, 166), 9, (223, 194, 163), -1)
    before = frame.copy()
    markings = np.ptp(frame, axis=2) > 20
    paint_ice(frame, cleaner.update(frame, board, 640))
    assert np.array_equal(frame[markings], before[markings])
    assert np.count_nonzero(frame != before) > 800


def test_seam_over_red_print_preserves_post_puck_stick_and_other_red_marks():
    tile = np.full((47, 155, 3), 214, np.uint8)
    cv2.putText(tile, "ICEBOX", (9, 34), 0, 1.14, (104, 92, 195), 5, cv2.LINE_AA)
    frame = np.full((360, 640, 3), 214, np.uint8)
    frame[157:204, 277:432] = tile
    cleaner = IceCleaner([tile])
    board = _rail(np.full(640, 85.))
    assert cleaner.update(frame, board, 640)
    for x in range(322, 340):
        f = frame.copy()
        f[115:298, x:x+3] = (107, 109, 110)
        cv2.line(f, (349, 192), (387, 176), (27, 39, 34), 2)
        cv2.circle(f, (380, 188), 3, (34, 33, 30), -1)
        cv2.line(f, (270, 201), (430, 201), (104, 92, 195), 1)
        cv2.rectangle(f, (302, 179), (311, 184), (24, 28, 207), -1)
        before = f.copy()
        patches = cleaner.update(f, board, 640)
        assert patches
        paint_ice(f, patches)
        assert np.array_equal(f[:, x:x+3], before[:, x:x+3])
        assert np.array_equal(f[201], before[201])
        protected = before.min(axis=2) < 60
        assert np.array_equal(f[protected], before[protected])
        assert np.count_nonzero(before[:, x-6:x] != f[:, x-6:x]) > 25


def test_curved_venue_name_leaves_blue_crest_centre_line_and_crossing_gear_alone():
    tile = np.full((104, 108, 3), 221, np.uint8)
    for i, letter in enumerate("HOCKEYICE"):
        row = 12 + i * 10
        x = round(14 + .04 * (row - 52) ** 2)
        cv2.putText(tile, letter, (x, row + 4), 0, .48, (128, 97, 174), 2, cv2.LINE_AA)
    rink = np.full((360, 640, 3), 221, np.uint8)
    rink[128:232, 174:282] = tile
    for y in range(104):
        x = round(208 + .04 * (y - 52) ** 2)
        rink[y + 128, x:420] = (162, 130, 101)
    cv2.line(rink, (320, 85), (331, 358), (110, 128, 180), 5)
    board = _rail(np.full(640, 85.))
    cleaner = IceCleaner([tile])
    assert cleaner.targets[0].arc
    assert cleaner.update(rink, board, 640)
    for displacement in range(10):
        frame = np.roll(rink, displacement, axis=1)
        cv2.circle(frame, (195, 180), 2, (21, 18, 19), -1)
        cv2.line(frame, (212, 141), (241, 184), (37, 35, 33), 1)
        before = frame.copy()
        paint_ice(frame, cleaner.update(frame, board, 640))
        keep = (before[:, :, 2] == 101) | (before.min(axis=2) < 60) | (np.arange(640) >= 300)
        assert np.array_equal(frame[keep], before[keep])
        assert np.count_nonzero(frame != before) > 900


def test_second_reference_does_not_restart_fade_on_an_established_sponsor():
    tile, image = _diagonal()
    board = _rail(np.full(640, 80.))
    cleaner = IceCleaner([tile, tile.copy()])
    assert len(cleaner.update(image, board, 640)) == 1
    first, second = cleaner.targets
    second.reset()
    first.confidence = .80
    for _ in range(14):
        patches = cleaner.update(image, board, 640)
        assert len(patches) == 1
        assert patches[0][2].max() == 255
        if 0 < second.fade < 8:
            assert patches[0][4] is first.shade
    assert second.confidence > first.confidence
    assert patches[0][4] is second.shade
