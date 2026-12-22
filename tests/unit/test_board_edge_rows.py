"""The first and last board rows are fully painted, and rail rows are left alone."""
import numpy as np
import pytest

from cleanfeed import gpu
from cleanfeed.geometry import BoardGeometry
from cleanfeed.reconstruct import render

WIDTH = 160


def _scene(top, bottom):
    frame = np.full((60, WIDTH, 3), (40, 40, 40), np.uint8)
    curve = np.ones(WIDTH)
    board = BoardGeometry(0, WIDTH, curve * bottom, curve * (bottom + 4), curve * top, curve > 0, 1.)
    return frame, board, np.full((16, WIDTH, 3), 200, np.float32)


def _cpu(frame, board, field):
    return render(frame, board, field, np.zeros(frame.shape[:2], np.uint8))[0]


def _cuda(frame, board, field, fused):
    torch = pytest.importorskip("torch")
    if not gpu.available():
        pytest.skip("NVIDIA GPU required")
    comp = gpu.GpuCompositor()
    mask = np.zeros((32, WIDTH), bool)
    if not fused:
        mask = torch.as_tensor(mask, device="cuda")  # takes the general tensor path
    out, _ = comp.composite(comp.upload(frame), 0, board.board_top, board.kick_top, field,
                            np.zeros(WIDTH, bool), fg_strip=mask)
    return comp.download(out)


PATHS = [pytest.param(_cpu, id="cpu"),
         pytest.param(lambda *a: _cuda(*a, True), id="cuda-kernel", marks=pytest.mark.gpu),
         pytest.param(lambda *a: _cuda(*a, False), id="cuda-tensor", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("paint", PATHS)
def test_small_board_has_no_unpainted_edge_rows(paint):
    # Rows 20..35 lie completely inside the board. Pixel y covers y-.5 to y+.5.
    frame, board, field = _scene(19.5, 35.5)
    out = paint(frame, board, field)
    assert np.all(out[20:36] == 200)
    assert np.array_equal(out[:20], frame[:20]) and np.array_equal(out[36:], frame[36:])


@pytest.mark.parametrize("paint", PATHS)
def test_rows_that_are_mostly_rail_are_untouched(paint):
    # Row 20 is 40% board, row 36 is 30% board. Both belong to the rails.
    frame, board, field = _scene(20.1, 35.8)
    out = paint(frame, board, field)
    assert np.array_equal(out[20], frame[20]) and np.array_equal(out[36], frame[36])
    assert np.all(out[21:36] == 200)


@pytest.mark.parametrize("paint", PATHS)
def test_tall_board_still_has_a_soft_edge(paint):
    frame = np.full((140, WIDTH, 3), 40, np.uint8)
    curve = np.ones(WIDTH)
    board = BoardGeometry(0, WIDTH, curve * 119.5, curve * 124, curve * 19.5, curve > 0, 1.)
    out = paint(frame, board, np.full((16, WIDTH, 3), 200, np.float32))
    assert 40 < out[20, 0, 0] < out[21, 0, 0] < out[24, 0, 0] == 200
