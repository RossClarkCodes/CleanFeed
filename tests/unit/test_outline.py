"""The final outline on distant boards: single pixels, kept whole or given away."""
import numpy as np
import pytest

from cleanfeed.frames import CpuFrame
from cleanfeed.geometry import BoardGeometry
from cleanfeed.outline import CHANNELS, OutlineNet, behind_exact, exact, inputs
from cleanfeed.printmem import Evidence

W, H = 200, 80
BOARD, PRINT, STICK = (204, 211, 215), (40, 60, 190), (26, 26, 30)


def _geometry(height=16., slope=.03, x0=6):
    x = np.arange(x0, W - 4, dtype=np.float64)
    top = 30.3 + slope * x
    return BoardGeometry(x0, W - 4, top + height, top + 1.25 * height, top, np.ones(len(x), bool), 1.)


@pytest.mark.parametrize("height", [11.5, 16., 23.7, 31.9])
def test_every_board_pixel_has_a_strip_row_of_its_own(height):
    g = _geometry(height)
    frame = np.zeros((H, W, 3), np.uint8)
    frame[..., 0] = np.arange(H)[:, None]
    strip, y, at = exact(CpuFrame(frame), g)
    np.testing.assert_array_equal(strip[..., 0], y)
    for j in range(0, g.width, 7):
        rows = np.arange(np.ceil(g.board_top[j]), np.floor(g.kick_top[j]) + 1).astype(int)
        v = (rows - g.board_top[j]) / (g.kick_top[j] - g.board_top[j])
        # The compositor looks a pixel up like this.
        np.testing.assert_array_equal(y[np.minimum((v * 32).astype(int), 31), j], rows)
    ramp = np.broadcast_to(np.arange(32, dtype=np.float32)[:, None, None], (32, g.width, 3))
    np.testing.assert_allclose(behind_exact(ramp, at)[..., 0], at.clip(0, 31), atol=.04)


def _evidence(shape, colour, times=6):
    no = np.zeros(shape, bool)
    behind = np.broadcast_to(np.float32(colour), (*shape, 3)).copy()
    return Evidence(no, no, no, np.zeros(shape, np.float32), np.ones(shape, bool), behind,
                    np.zeros_like(behind), np.full(shape, times, np.uint8))


def _stick(height=16.):
    """A dark stick crosses a printed board that was seen before."""
    g = _geometry(height)
    frame = np.full((H, W, 3), 120, np.uint8)
    y = np.arange(H)[:, None]
    band = np.zeros((H, W), bool)
    band[:, g.x0:g.x1] = (y >= g.board_top) & (y <= g.kick_top)
    frame[band] = PRINT
    frame[:, 90:94] = STICK
    return g, frame


def test_known_print_is_given_away_and_a_stick_is_kept():
    g, frame = _stick()
    shape = (32, g.width)
    score = np.full(shape, -6., np.float32)
    score[:, 84:88] = 6
    mask = np.zeros(shape, bool)
    mask[:, 74:98] = True         # the older rules leave a wide margin
    keep, strip = OutlineNet()(CpuFrame(frame), g, _evidence(shape, PRINT), score, mask, 16.)
    assert keep.shape == shape and keep.dtype == bool and strip.shape == (*shape, 3)
    assert keep[2:-2, 84:88].all()
    assert keep[2:-2].mean() < .1


def test_an_object_only_the_print_memory_noticed_is_kept():
    g, frame = _stick()
    shape = (32, g.width)
    mask = np.zeros(shape, bool)
    mask[:, 82:90] = True
    keep, _ = OutlineNet()(CpuFrame(frame), g, _evidence(shape, PRINT), np.full(shape, -3., np.float32), mask, 16.)
    assert keep[2:-2, 84:88].mean() > .9


@pytest.mark.parametrize("width", [181, 182, 183, 184])
def test_any_board_width(width):
    x = np.zeros((1, CHANNELS, 32, width), np.float32)
    assert OutlineNet()._odds(x).shape == (32, width)


def test_print_never_seen_is_no_evidence():
    g = _geometry()
    shape = (32, g.width)
    strip = np.full((*shape, 3), 100, np.uint8)
    seen = _evidence(shape, STICK, times=0)
    x = inputs(strip, seen.behind, seen, np.zeros(shape, np.float32), np.zeros(shape, bool), 16.)
    assert not x[0, 3:10].any()


def test_a_pixel_unlike_all_print_around_it_is_kept_whatever_the_network_says(monkeypatch):
    g, frame = _stick()
    frame[:, 120] = PRINT
    frame[:, 121] = (90, 100, 215)      # a little off, as at the edge of a letter
    shape = (32, g.width)
    net = OutlineNet()
    monkeypatch.setattr(net, "_odds", lambda x: np.full(shape, -20., np.float32))
    args = np.full(shape, -6., np.float32), np.zeros(shape, bool), 16.
    keep, _ = net(CpuFrame(frame), g, _evidence(shape, PRINT), *args)
    assert keep[2:-2, 84:88].all() and not keep[2:-2, 88:].any()
    keep, _ = net(CpuFrame(frame), g, _evidence(shape, PRINT, times=1), *args)
    assert not keep.any()
