"""Lighting of the rectified board, independently of geometry and player detection."""

import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.reconstruct import STRIP_ROWS, BoardModel

WIDTH = 960


def _surface():
    row = np.linspace(-5, 5, STRIP_ROWS, dtype=np.float32)[:, None, None]
    col = np.linspace(-6, 6, WIDTH, dtype=np.float32)[None, :, None]
    return row + col + np.array([179, 180, 182], np.float32)


def _update(model, strip, keep=None, shift=0.0):
    edge = np.zeros(WIDTH, np.float32)
    g = BoardGeometry(0, WIDTH, edge + STRIP_ROWS, edge + STRIP_ROWS + 5, edge, np.ones(WIDTH, bool), 1.)
    return model.update(strip, g, keep_cols=keep, shift_x=shift, strip=strip)


def test_blurred_print_does_not_reverse_the_vertical_lighting():
    clean = _surface()
    printed = np.repeat(clean, 2, axis=0)
    for x in range(24, WIDTH, 80):
        printed[5:26, x:x + 12] = (35, 35, 35)
        printed[6:12, x:x + 33] = (35, 35, 35)
        printed[20:25, x:x + 33] = (90, 45, 20)
    blurred = cv2.GaussianBlur(printed, (9, 5), sigmaX=1.7)
    field = _update(BoardModel(), blurred)
    assert field.dtype == np.float32
    assert np.abs(field - clean).mean() < 1.5
    assert field[-3].mean() - field[2].mean() > 5


def test_panel_changes_do_not_pulse_and_reset_drops_history():
    model = BoardModel()
    clean = _surface()
    first = _update(model, clean)
    panel = np.full_like(clean, (30, 40, 200))
    panel[6:10, 200:260] = 253
    # Sparse white letters on a saturated ad cannot set the board lighting.
    assert np.array_equal(_update(model, panel), first)
    # A bright panel cannot produce a sudden flash. A fresh shot locks on directly.
    bright = np.full_like(clean, 222.)
    updated = _update(model, bright)
    assert 0 < np.max(np.abs(updated - first)) <= 0.76
    model.reset()
    np.testing.assert_allclose(_update(model, bright), bright, atol=.01)


def test_foreground_is_excluded_and_pan_does_not_wrap_between_edges():
    keep = np.zeros(WIDTH, bool)
    keep[120:225] = True
    clean = _surface()
    occluded = clean.copy()
    occluded[:, keep] = 245.
    model = BoardModel()
    first = _update(model, occluded, keep)
    np.testing.assert_allclose(first, _update(BoardModel(), clean, keep), atol=.01)
    flat_ad = np.full_like(clean, (15, 80, 220))
    shifted = _update(model, flat_ad, shift=20.)
    np.testing.assert_array_equal(shifted[:, 20:], first[:, :-20])
    np.testing.assert_array_equal(shifted[:, :20], np.repeat(first[:, :1], 20, axis=1))
