"""The thumbnail worker must finish or fail before the next frame touches tracker state."""

from threading import Event, get_ident

import numpy as np
import pytest

from cleanfeed import pipeline
from cleanfeed.reconstruct import render

from .test_ice import _rink


def test_compose_sparse_foreground_between_tiles():
    frame, board = _rink()
    frame[:] = (75, 60, 101)
    source = frame.copy()
    board.board_top[:] = 37
    board.kick_top[:] = 69
    field = np.full((16, 640, 3), (188, 190, 191), np.float32)
    keep = np.zeros(frame.shape[:2], np.uint8)
    keep[:, 148] = 255
    mask = np.zeros((32, 640), bool)
    mask[12, 123:133] = True
    mask[5, 254:262] = True
    out, alpha = render(frame, board, field, keep, fg_strip=mask, feather_frac=0)
    expected = np.zeros_like(keep)
    expected[38:69] = 255
    expected[37:69][mask] = 0
    expected[:, 148] = 0
    assert np.array_equal(alpha, expected)
    assert np.array_equal(out[expected == 0], source[expected == 0])
    assert np.all(out[expected > 0] == (188, 190, 191))
    assert np.array_equal(frame, source)


def _front(frame, board):
    return {"cut": False, "g": board, "dx": 0, "dy": 0, "boxes": [], "small": frame, "t": {}}


def test_guard_error_drains_tracker_before_reset(monkeypatch):
    pipe = pipeline.build_default(device="cpu", clean_glass=False)
    frame, board = _rink()
    worker = Event()
    foreground = Event()
    completed = Event()
    owner = get_ident()

    class Tracker:
        def update(self, small, g, w, boxes):
            assert get_ident() != owner
            worker.set()
            assert foreground.wait(5)
            completed.set()
            return []

        def reset(self):
            assert completed.is_set()

    def fail(*args):
        assert get_ident() == owner and worker.wait(5)
        foreground.set()
        raise RuntimeError("guard failure")

    pipe.ice = Tracker()
    monkeypatch.setattr(pipe.guard, "update", fail)
    with pytest.raises(RuntimeError, match="guard failure"):
        pipe.process(frame, _front(frame, board))
    pipe.reset()


def test_surface_result_and_error_are_synchronous(monkeypatch):
    pipe = pipeline.build_default(device="cpu", clean_glass=False)
    frame, board = _rink()

    class Tracker:
        def update(self, *args):
            raise ValueError("tracker failure")

    pipe.ice = Tracker()
    with pytest.raises(ValueError, match="tracker failure"):
        pipe.process(frame, _front(frame, board))
