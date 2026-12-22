"""An export may reconnect a crossing only with independent picture evidence."""
import cv2
import numpy as np
import pytest

from cleanfeed.ice import IceCleaner, paint_ice
from cleanfeed.ice_window import IceFrame, IceWindow

from .test_ice_window import _rink, _strengths
from .test_nearice import _frame, _sample


def _crossing(monkeypatch, barrier):
    tracker = IceCleaner([_rink(0)[0][116:162, 128:222].copy()])
    owner = tracker.targets[0]
    win = IceWindow()
    results = []
    for j in range(19):
        frame, g = _rink(j)
        boxes = []
        if 7 <= j <= 9:
            # Simulate losing the flow points behind a skater.
            cv2.rectangle(frame, (160+j, 107), (180+j, 164), (48, 36, 31), -1)
            cv2.circle(frame, (143+j, 143), 2, (16, 14, 17), -1)
            tracker.matches = []
            owner.fade = 0
            patches = []
            if j == 8:
                if barrier == "absent":
                    frame[:] = 230
                if barrier == "score":
                    boxes = [(140, 121, 195, 153)]
        else:
            patches = tracker.update(frame, g, 640, exporting=True)
            assert patches
        data = {"ice": patches, "g": g}
        if j == 8 and barrier == "no_board":
            data = None
        snap = IceFrame((data, 1., j == 8 and barrier == "cut"), tracker, frame, boxes, 640)
        results.append((frame, data))
        # Remove optical flow only for reverse verification, leaving the
        # independent endpoint measurements and reference matching intact.
        with monkeypatch.context() as m:
            m.setattr(owner, "_align", lambda gray, guess: None)
            win.append(snap)
    while win.pending:
        win.finish()
    return results


def test_ice_short_gap_uses_current_ink_and_preserves_foreground(monkeypatch):
    seq = _crossing(monkeypatch, None)
    assert _strengths(seq) == [255] * len(seq)
    for frame, data in seq[7:10]:
        before = frame.copy()
        paint_ice(frame, data["ice"])
        protected = before.max(axis=2) < 75
        assert np.array_equal(before[protected], frame[protected])
        assert np.count_nonzero(before != frame) > 300


@pytest.mark.parametrize("barrier", ["cut", "absent", "score", "no_board"])
def test_ice_short_gap_never_bridges_a_barrier(monkeypatch, barrier):
    assert _strengths(_crossing(monkeypatch, barrier))[7:10] == [0, 0, 0]


def test_ice_export_confirmed_oval_entry_does_not_wait_for_static_camera():
    tile = _sample("oval")
    cleaner = IceCleaner([tile])
    win = IceWindow()
    seq = []
    for offset in range(24):
        frame, g = _frame(tile, 255, 306)
        frame = np.roll(frame, -275 + 5 * offset, axis=1)
        patches = cleaner.update(frame, g, 640, exporting=True)
        data = {"ice": patches, "g": g}
        win.append(IceFrame((data, 1., False), cleaner, frame, (), 640))
        seq.append((frame, data))
    while win.pending:
        win.finish()
    assert _strengths(seq) == [255] * len(seq)
