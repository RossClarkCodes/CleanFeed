"""Cold-start, occlusion and shading on oblique end-zone wordmarks."""
import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _end(side):
    ink = (158, 136, 135) if side == -1 else (122, 110, 190)
    mask = np.zeros((66, 158), np.uint8)
    cv2.putText(mask, "SCOREBOARD", (7, 20), 0, .65, 255, 2, cv2.LINE_AA)
    transform = np.float32([[1, 0, 0], [.25 * side, 1, 38 if side < 0 else 0]])
    mask = cv2.warpAffine(mask, transform, (158, 66)) > 128
    ref = np.full((66, 158, 3), 211, np.uint8)
    ref[mask] = ink
    clean = np.empty((360, 640, 3), np.uint8)
    clean[:] = 211
    clean[180:246] = np.linspace(194, 228, 66, dtype=np.uint8)[:, None, None]
    f = clean.copy()
    left = -30 if side < 0 else 512
    x, y = np.nonzero(mask)[::-1]
    valid = (x + left >= 0) & (x + left < 640)
    f[180 + y[valid], left + x[valid]] = ink
    rail = np.full(640, 80.)
    g = BoardGeometry(0, 640, rail - 4, rail, rail - 28, np.ones(640, bool), 1.)
    return IceCleaner([ref]), g, f, clean


@pytest.mark.parametrize("side", [-1, 1])
def test_clipped_diagonal_can_start_on_its_first_frame(side):
    cleaner, board, frame, clean = _end(side)
    original = frame.copy()
    patches = cleaner.update(frame, board, 640)
    assert patches
    paint_ice(frame, patches)
    ink = np.any(original != clean, axis=2)
    assert np.mean(cv2.absdiff(frame, clean)[ink]) < 5
    # A hard cut to clean ice must clear the old position immediately.
    assert not cleaner.update(clean, board, 640)


def test_partial_print_never_overwrites_a_skate_or_post():
    cleaner, board, raw, _ = _end(-1)
    for i in range(23):
        frame = np.roll(raw, i, axis=1)
        frame[130:268, 46+i:49+i] = 107
        cv2.line(frame, (33 + 2*i, 210), (60 + 2*i, 230), (29, 31, 33), 2)
        cv2.circle(frame, (35 + 2*i, 218), 2, (23, 20, 22), -1)
        before = frame.copy()
        paint_ice(frame, cleaner.update(frame, board, 640))
        protected = before.max(axis=2) <= 107
        assert np.array_equal(frame[protected], before[protected])
        assert np.count_nonzero(frame != before) > 300


@pytest.mark.parametrize("side", [-1, 1])
def test_recent_ink_can_bridge_missing_flow_but_never_a_cut(monkeypatch, side):
    cleaner, board, frame, clean = _end(side)
    for _ in range(10):
        assert cleaner.update(frame, board, 640)
    target = cleaner.targets[0]
    # Lost flow can only be replaced by freshly visible reference colour.
    monkeypatch.setattr(target, "_align", lambda gray, guess: None)
    for n in range(1, 7):
        current = np.roll(frame, n, axis=1)
        current[:, 66:83] = (37, 29, 23)
        current[:, 547:564] = (37, 29, 23)
        patches = cleaner.update(current, board, 640)
        assert len(patches) == 1
        assert target.fade == 8
        paint_ice(current, patches)
        assert np.all(current[:, 66:83] == (37, 29, 23))
        assert np.all(current[:, 547:564] == (37, 29, 23))
    assert not cleaner.update(clean, board, 640)
