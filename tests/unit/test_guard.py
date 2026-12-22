"""Regression tests for the board mask and the packaged CPU and CUDA models."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cleanfeed.frames import CpuFrame
from cleanfeed.geometry import detect_board
from cleanfeed.guard import ForegroundGuard
from cleanfeed.pipeline import build_default
from tests.unit.test_engine import BOARD_TOP, KICK_TOP, WHITE, rink_frame


def test_ad_touching_yellow_strip_does_not_raise_rail():
    f = rink_frame(False)
    f[BOARD_TOP + 2:KICK_TOP, 400:635] = (12, 183, 232)
    g = detect_board(f)
    assert g is not None
    assert np.max(np.abs(g.board_top - BOARD_TOP)) < 3
    assert np.max(np.abs(g.kick_top - KICK_TOP)) < 2


def test_disconnected_sides_do_not_authorize_ice_between_them():
    f = rink_frame()
    f[BOARD_TOP:, 215:735] = (231, 233, 233)
    g = detect_board(f)
    assert g is None or g.width < 300


def test_ad_rotation_and_foreground_debug_mask():
    p = build_default("cpu")
    f = rink_frame(True, 400)
    assert not p.process(f).edited
    assert p.process(f).edited
    rot = f.copy()
    rot[BOARD_TOP + 6:KICK_TOP - 6, 250:400] = (20, 40, 205)
    rot[BOARD_TOP + 6:KICK_TOP - 6, 430:610] = (20, 40, 205)
    r = p.process(rot)
    assert r.edited
    assert r.foreground_mask[BOARD_TOP + 20, 415] == 255
    assert not np.any(r.foreground_mask[r.board_mask == 0])
    assert np.array_equal(r.output[r.foreground_mask > 0], rot[r.foreground_mask > 0])
    assert np.abs(r.output[BOARD_TOP + 18, 490].astype(int) - WHITE).max() <= 10
    p.reset()
    assert not p.process(rot).edited


def test_faint_streak_on_dark_ad_is_protected():
    f = rink_frame()
    f[BOARD_TOP + 5:KICK_TOP - 5, 300:520] = 43
    p = build_default("cpu")
    p.process(f)
    cv2.ellipse(f, (390, BOARD_TOP + 19), (5, 1), 0, 0, 360, (24, 24, 24), -1)
    r = p.process(f)
    assert r.edited
    assert np.array_equal(r.output[BOARD_TOP + 19, 386:395], f[BOARD_TOP + 19, 386:395])


def test_black_lettering_and_separate_dark_puck():
    f = rink_frame(False)
    cv2.putText(f, "Home of the Hawks", (130, BOARD_TOP + 29),
                cv2.FONT_HERSHEY_SIMPLEX, .84, (18, 18, 18), 3, cv2.LINE_AA)
    p = build_default("cpu")
    p.process(f)
    cv2.ellipse(f, (580, BOARD_TOP + 19), (4, 1), 0, 0, 360, (22, 22, 22), -1)
    r = p.process(f)
    letters = np.s_[BOARD_TOP:KICK_TOP, 120:440]
    ink = f[letters][:, :, 0] < 50
    assert ink.sum() > 500
    assert (r.output[letters][:, :, 0][ink] > 150).mean() > .9
    assert np.array_equal(r.output[BOARD_TOP + 19, 577:584], f[BOARD_TOP + 19, 577:584])


@pytest.mark.gpu
def test_packaged_cuda_guard_matches_cpu_on_fixed_strip():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    f = rink_frame(True, 400)
    g = detect_board(f)
    _, a = ForegroundGuard(False)._predict(CpuFrame(f), g)
    _, b = ForegroundGuard(True)._predict(CpuFrame(f), g)
    assert np.mean((a > -2.6) != (b > -2.6)) < .003
    assert np.isfinite(b).all()

