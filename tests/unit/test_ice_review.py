"""User-reviewed ice samples stay local to the requested export."""

import os
from threading import Event

import cv2
import numpy as np
import pytest

from cleanfeed import ice_scan, profiles
from cleanfeed.ice import IceCleaner

from .test_ice import _rink, _sample


@pytest.mark.parametrize("gain", [1., .82])
def test_find_print_once_and_track_unmodified_values(tmp_path, monkeypatch, gain):
    src = tmp_path / "new.mp4"
    src.touch()
    frame, board = _rink(26)
    frame = cv2.convertScaleAbs(frame, alpha=gain)
    before = frame.copy()
    monkeypatch.setattr(ice_scan, "detect_board", lambda *a, **k: board)
    monkeypatch.setattr(ice_scan, "_keyframes", lambda *args: (frame for _ in range(3)))
    samples = ice_scan.scan_ice(str(src), Event())
    assert len(samples) == 1
    assert np.array_equal(frame, before)
    assert samples[0].max() == frame.max()
    assert IceCleaner(samples).update(frame, board, 640)


def test_cancelling_stops_decoder(tmp_path, monkeypatch):
    src = tmp_path / "new.mp4"
    src.touch()
    stop = Event()
    closed = []

    def decode(*args):
        try:
            stop.set()
            yield _rink()[0]
            pytest.fail("Continued reading after cancellation")
        finally:
            closed.append(True)

    monkeypatch.setattr(ice_scan, "_keyframes", decode)
    assert not ice_scan.scan_ice(str(src), stop)
    assert closed == [True]
    assert not ice_scan.scan_ice(str(src), stop)
    assert closed == [True]


@pytest.mark.parametrize("registered", [False, True])
def test_manual_review_is_opt_in_and_resettable(monkeypatch, registered):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QTimer

    from cleanfeed.app import export, ice_review, window

    app = widgets.QApplication.instance() or widgets.QApplication([])
    samples = (_sample(), _sample().copy())
    profile = IceCleaner(samples) if registered else None
    monkeypatch.setattr(profiles, "load_registered", lambda *a: profile)
    monkeypatch.setattr(ice_review, "scan_ice", lambda *a: samples)
    monkeypatch.setattr(export.ExportJob, "start", lambda self: setattr(self, "state", "done"))
    d = window.ExportDialog(None, "game.mp4", window.Quality.QUALITY, auto_ice=True)
    d.show()
    try:
        app.processEvents()
        dialog = ice_review.IceReview(d, "game.mp4", d.references)
        if not registered:
            dialog.result.result(5)
            dialog._poll()
        assert dialog.chosen == ((0, 1) if registered else ())
        dialog.cards[0].click()
        assert dialog.chosen == ((1,) if registered else (0,))
        dialog.reject()
        assert dialog.stop.is_set() and d.chosen is None

        def select_none(self):
            if not self.cards:
                self.result.result(5)
                self._poll()
            for card in self.cards:
                if card.isChecked():
                    card.click()
            QTimer.singleShot(0, self.accept)
            return widgets.QDialog.exec(self)

        monkeypatch.setattr(ice_review.IceReview, "exec", select_none)
        d.review_btn.click()
        assert d.chosen == ()
        d.start()
        assert d.job.ice_samples == () and not d.review_btn.isEnabled()
        d._poll()
        d.reset_ice.click()
        assert d.chosen is None
        assert d.auto_ice.isVisible() != registered
        assert d.auto_ice.isChecked()
    finally:
        d.close()
