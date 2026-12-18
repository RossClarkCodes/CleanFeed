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


def run(p, f, n: int = 6):
    """Feed the same frame n times (the plate key needs a couple of frames to lock on)."""
    r = None
    for _ in range(n):
        r = p.process(f)
    return r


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
    assert not p.process(f).edited          # lock-on frame shows the original
    r = run(p, f)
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
    r = run(p, f)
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


def test_stick_over_ad_not_touching_kick_plate_is_kept():
    """A thin stick crossing the ad that appears after lock-on must survive (plate key)."""
    p = build_default(device="cpu")
    f = rink_frame()
    run(p, f)
    g = f.copy()
    import cv2
    cv2.line(g, (330, BOARD_TOP + 8), (480, KICK_TOP - 10), (25, 25, 25), 3)    # dark stick inside the band
    r = p.process(g)
    stick = np.zeros((H, W), bool)
    tmp = np.zeros((H, W), np.uint8)
    cv2.line(tmp, (330, BOARD_TOP + 8), (480, KICK_TOP - 10), 255, 3)
    stick = tmp > 0
    assert r.edited
    assert changed(r.output, g, tol=6)[stick].mean() < 0.02


def test_white_jersey_on_white_board_area_untouched():
    p = build_default(device="cpu")
    f = rink_frame()
    run(p, f)
    g = f.copy()
    g[BOARD_TOP + 4:KICK_TOP - 4, 600:640] = (240, 240, 240)       # white jersey over plain white board
    r = p.process(g)
    assert changed(r.output, g, tol=6)[BOARD_TOP + 4:KICK_TOP - 4, 600:640].mean() < 0.02


@pytest.mark.gpu
def test_gpu_plate_matches_cpu_plate():
    """The CUDA ad plate must make the same keep/edit decisions as the CPU reference."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from cleanfeed.plate import AdPlate
    from cleanfeed.plate_gpu import GpuAdPlate

    rng = np.random.default_rng(0)
    base = rng.uniform(40, 230, (32, 400, 3)).astype(np.float32)
    base[:, 150:260] = 235.0                                          # plain white stretch
    excl = np.zeros(400, bool)
    excl[300:320] = True
    cpu, gpu = AdPlate(), GpuAdPlate()
    for t in range(10):
        s = base.copy()
        if t >= 6:
            s[8:20, 100 + 3 * t:104 + 3 * t] = 10.0                   # a moving dark stick
        fc, wc = cpu.update(s, 0, 0.0, exclude_cols=excl)
        fg, wg = gpu.update(torch.from_numpy(s).permute(2, 0, 1).cuda().contiguous(), 0, 0.0, exclude_cols=excl)
        assert wc == wg
        mismatch = (fc != fg.cpu().numpy()).mean()
        assert mismatch < 0.002, f"frame {t}: {mismatch:.4f} of key pixels differ"
