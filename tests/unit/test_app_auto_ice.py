"""Headless controls and tracker lifetime, with CPU playback and no private recordings."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from cleanfeed import profiles, video
from cleanfeed.app import engine, export, modes, sources
from cleanfeed.auto_ice import AutoIce
from cleanfeed.ice import IceCleaner

from .test_ice import _sample


@pytest.fixture
def sources_stub(monkeypatch):
    def source(path):
        frame = np.zeros((360, 640, 3), np.uint8)
        return SimpleNamespace(path=path, label=path, fps=60, duration=1, frames=60, frame_duration=1/60,
                               has_audio=False, open=lambda t: [(round(t * 60), t, frame)])

    monkeypatch.setattr(engine, "FileSource", source)
    monkeypatch.setattr(sources, "FileSource", source)
    monkeypatch.setattr(video, "probe", lambda path: SimpleNamespace(fps=60))
    monkeypatch.setattr(profiles, "load_registered", lambda path: IceCleaner([_sample()]) if path == "known.mp4" else None)


@pytest.mark.parametrize(("path", "enabled", "expected"), [
    ("known.mp4", False, IceCleaner),
    ("known.mp4", True, IceCleaner),
    ("new.mp4", False, type(None)),
    ("new.mp4", True, AutoIce),
])
def test_export_priority(monkeypatch, sources_stub, path, enabled, expected):
    job = export.ExportJob(path, "unused.mp4", device="cpu", resident=False, auto_ice=enabled)
    trackers = []
    monkeypatch.setattr(job, "_run_pipes", lambda pipe, info: trackers.append(pipe.ice) is None)
    job._run()
    assert job.state == "done"
    assert isinstance(trackers[0], expected)


def test_more_menu_and_export_checkbox(monkeypatch, sources_stub):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    from cleanfeed.app import window

    from .test_app_window import pump

    app = widgets.QApplication.instance() or widgets.QApplication([])
    monkeypatch.setattr(window, "PlaybackEngine", lambda **kw: engine.PlaybackEngine(device="cpu", gpu_resident=False, **kw))
    monkeypatch.setattr(export.ExportJob, "start", lambda job: None)
    w = window.MainWindow(enable_audio=False, list_devices=False)
    w.show()
    e = w.engine

    def current_tracker():
        assert pump(app, 5, lambda: e.current is not None and e.current.generation == e.gen)
        assert e.pipeline_error is None
        return e.pipe.ice

    try:
        action = w.auto_ice_action
        assert action in w.more_btn.menu().actions() and action.isCheckable()
        assert w.open_path("new.mp4") and not action.isChecked()
        assert current_tracker() is None
        action.trigger()
        first = current_tracker()
        assert e.auto_ice and isinstance(first, AutoIce)
        w.set_mode(modes.Quality.PERFORMANCE)
        next_tracker = current_tracker()
        assert isinstance(next_tracker, AutoIce) and next_tracker is not first
        w.export_btn.click()
        dialog = w._export_dialog
        assert dialog.auto_ice.isChecked()
        dialog.auto_ice.click()
        dialog.start_btn.click()
        assert not dialog.job.auto_ice and not dialog.auto_ice.isEnabled()
        dialog.close()
        assert e.auto_ice
        action.trigger()
        assert current_tracker() is None
        action.trigger()
        assert isinstance(current_tracker(), AutoIce)
        assert w.open_path("known.mp4") and not action.isChecked() and not e.auto_ice
        assert isinstance(current_tracker(), IceCleaner)
        action.trigger()
        assert isinstance(current_tracker(), IceCleaner)
    finally:
        w.close()
