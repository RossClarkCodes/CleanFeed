"""Engine unit tests on tiny hand-built frames (independent of the synthetic evaluation suite)."""

from __future__ import annotations

import numpy as np
import pytest

from cleanfeed.api import Passthrough
from cleanfeed.geometry import detect_board
from cleanfeed.pipeline import build_default

W, H = 960, 540
BOARD_TOP, KICK_TOP, KICK_BOT = 200, 240, 252
WHITE = (226, 228, 230)


def rink_frame(ad: bool = True, occluder_x: int | None = None, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.empty((H, W, 3), np.uint8)
    f[:BOARD_TOP] = rng.integers(20, 120, (BOARD_TOP, W, 3), dtype=np.uint8)    # glass / crowd clutter
    f[BOARD_TOP:KICK_TOP] = WHITE                                                  # board face
    f[KICK_TOP:KICK_BOT] = (20, 200, 235)                                         # yellow kick plate (BGR)
    f[KICK_BOT:] = (238, 236, 232)                                                # ice
    if ad:
        f[BOARD_TOP + 6:KICK_TOP - 6, 300:520] = (170, 60, 20)                    # blue ad panel
    if occluder_x is not None:
        f[150:330, occluder_x:occluder_x + 30] = (30, 30, 160)                    # player in front of boards
    return f


def changed(a: np.ndarray, b: np.ndarray, tol: int = 0) -> np.ndarray:
    return np.abs(a.astype(int) - b.astype(int)).max(axis=2) > tol


def test_geometry_finds_band():
    g = detect_board(rink_frame())
    assert g is not None and g.confidence > 0.5
    mid = g.width // 2
    assert abs(g.kick_top[mid] - KICK_TOP) < 2.5
    assert abs(g.board_top[mid] - BOARD_TOP) < 4


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_ad_removed_and_nothing_outside_band_changes(device):
    if device == "cuda":
        pytest.importorskip("torch")
        import torch
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
    p = build_default(device=device)
    f = rink_frame()
    r = p.process(f)
    assert r.edited
    out = r.output
    # ad pixels (away from the band edges) now look like the white board
    core = out[BOARD_TOP + 10:KICK_TOP - 10, 320:500].astype(int)
    assert np.abs(core - np.array(WHITE)).max() <= 8
    # nothing outside the band (+1 px for anti-aliased edges) changed
    outside = np.ones((H, W), bool)
    outside[BOARD_TOP - 1:KICK_TOP + 1] = False
    assert not changed(out, f)[outside].any()


def test_occluder_in_front_of_boards_is_untouched():
    p = build_default(device="cpu")
    f = rink_frame(occluder_x=400)       # player stands over the ad
    r = p.process(f)
    assert r.edited
    assert not changed(r.output, f)[150:330, 400:430].any()


def test_no_rink_means_bit_exact_passthrough():
    rng = np.random.default_rng(3)
    f = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    r = build_default(device="cpu").process(f)
    assert not r.edited
    assert np.array_equal(r.output, f)


def test_cut_detected_between_unrelated_shots():
    p = build_default(device="cpu")
    p.process(rink_frame())
    r = p.process(np.full((H, W, 3), (40, 40, 160), np.uint8))
    assert r.shot_cut and not r.edited


def test_passthrough_control():
    f = rink_frame()
    assert Passthrough().process(f).output is f
