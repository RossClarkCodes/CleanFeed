"""False rail selection and dark artwork near play."""

import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry, detect_board
from cleanfeed.pipeline import _retry_plate
from cleanfeed.steady import BoardHistory, BoardLock


def test_lower_yellow_crest_not_a_second_kickplate():
    image = np.full((360, 640, 3), 50, np.uint8)
    image[103:127] = 212
    image[127:132] = (18, 185, 235)
    image[132:] = 233
    image[100:132, 143:152] = (210, 80, 12)
    cv2.line(image, (0, 224), (132, 246), (18, 185, 235), 7)
    g = detect_board(image)
    assert g is not None
    assert g.x0 == 0 and g.x1 == 640
    np.testing.assert_allclose(g.kick_top, 126.5, atol=1)


def test_orange_ad_with_narrow_seam_cannot_replace_level_rail():
    frame = np.full((360, 640, 3), 61, np.uint8)
    frame[106:132] = 220
    frame[132:139] = (20, 186, 236)
    frame[139:] = 232
    # The ad is separated from the yellow kickplate by a pale one-row seam.
    # A thin interruption separates the visible sections of the actual rail.
    frame[106:131, :189] = (22, 159, 243)
    frame[131, :189] = 230
    frame[102:142, 189:197] = 44
    frame[110:120, 15:188] = 222
    g = detect_board(frame)
    assert g is not None
    np.testing.assert_allclose(g.kick_top[30:170], 131.5, atol=2.)
    assert g.board_top[30:170].min() > 99


def test_print_rejects_new_streak_and_protects_rail():
    width = 820
    g = BoardGeometry(0, width, np.full(width, 145.), np.full(width, 153.),
                      np.full(width, 100.), np.ones(width, bool), 1.)
    occ = np.zeros(width, bool)
    strip = np.full((32, width, 3), 201, np.uint8)
    strip[:, 112:200] = 52
    strip[5:27, 250:255] = 57
    strip[5:27, 269:277] = 76
    fg = np.zeros((32, width), bool)
    scores = np.full(fg.shape, -4., np.float32)
    history = BoardHistory()
    history.update(strip.copy(), fg.copy(), g, 0., scores, occ)
    fg[7:25, 112:200] = True
    fg[7:25, 250:255] = True
    fg[7:25, 269:277] = True
    out = history.update(strip.copy(), fg.copy(), g, 0., scores, occ)
    assert not out[11:20, 119:180].any()
    assert not out[11:20, 251:254].any()
    strip[11:14, 136:145] = 43
    moving = np.ones_like(fg, np.uint8)
    assert history.update(strip.copy(), fg.copy(), g, 0., scores, occ, moving)[11:14, 136:145].all()
    assert history.update(strip.copy(), fg.copy(), g, 0., scores, occ, moving)[11:14, 136:145].all()
    occ[174:189] = True
    out = history.update(strip.copy(), fg.copy(), g, 0., scores, occ)
    assert out[11:14, 136:145].all()
    assert out[11:20, 174:189].all()
    still = history.update(strip.copy(), fg.copy(), g, 0., scores, occ)
    assert still[11:14, 136:145].all()
    history.reset()
    first = history.update(strip.copy(), fg.copy(), g, 0., scores, occ)
    assert np.array_equal(first, fg)


def test_solid_celebration_graphic_is_retained_until_clear_or_cut():
    state = BoardHistory()
    image = np.full((32, 960, 3), (82, 54, 25), np.uint8)
    image[:, 140:265] = 220
    mask = np.zeros((32, 960), bool)
    occ = np.zeros(960, bool)
    assert state.preserve_graphic(image, mask, occ)
    image[:] = 200
    assert all(state.preserve_graphic(image, mask, occ) for _ in range(3))
    assert not state.preserve_graphic(image, mask, occ)
    image[:, :535] = 51
    assert not state.preserve_graphic(image, mask, occ)
    mask[:, 70:307] = True
    # A local dark panel cannot suppress cleaning over the whole rink.
    assert not state.preserve_graphic(image, mask, occ)
    image[:] = 200
    for start in range(0, 960, 320):
        image[:, start:start + 184] = 51
    assert state.preserve_graphic(image, mask, occ)
    state.reset()
    occ[70:307] = True
    assert not state.preserve_graphic(image, mask, occ)


def test_unrelated_sponsors_do_not_trigger_full_board_fallback():
    state = BoardHistory()
    image = np.full((32, 960, 3), (198, 50, 9), np.uint8)
    image[:, 320:640] = (12, 39, 178)
    image[:, 640:] = (72, 103, 7)
    mask = np.ones((32, 960), bool)
    assert not state.preserve_graphic(image, mask, np.zeros(960, bool))


def test_recovery_uses_only_visible_rails():
    frame = np.full((360, 640, 3), 53, np.uint8)
    frame[103:127] = 212
    frame[127:132] = (18, 185, 235)
    frame[132:] = 233
    prev = detect_board(frame)
    assert prev is not None
    assert _retry_plate(None, prev, frame, 640, 0., 0.) is not None
    assert _retry_plate(None, prev, frame, 640, 60., 0.) is None
    frame[:, :470] = 41
    assert _retry_plate(None, prev, frame, 640, 0., 0.) is None
    assert _retry_plate(None, prev, np.zeros_like(frame), 640, 0., 0.) is None


def test_lock_suppresses_short_reacquisitions_without_waiting_across_cuts():
    gate = BoardLock()
    assert gate.update(True)
    assert not gate.update(False)
    assert not any(gate.update(True) for _ in range(3))
    assert gate.update(True)
    assert not gate.update(False)
    assert not any(gate.update(True) for _ in range(6))
    assert gate.update(True)
    assert not gate.update(False)
    assert gate.update(True, cut=True)
    assert all(gate.update(True) for _ in range(40))
    assert not gate.update(False)
    assert not any(gate.update(True) for _ in range(3))
    assert gate.update(True)
