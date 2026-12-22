"""Audio-clock startup, frame accuracy on seeks and playback of finished files."""

import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from cleanfeed.app import engine
from cleanfeed.app.audio import WallClock


def _poll(player, predicate, timeout=5):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        frame = player.tick()
        if frame is not None:
            player.on_presented(frame, time.perf_counter())
        if predicate():
            return
        time.sleep(.002)
    raise AssertionError("Timed out waiting for playback")


@pytest.fixture
def sources(monkeypatch):
    calls = []
    gate = threading.Event()
    gate.set()

    class Pipe:
        device = "cpu"

        def process(self, data):
            calls.append(int(data[0, 0, 0]))
            gate.wait(4)
            return SimpleNamespace(output=data, timings_ms={"total": 1.0}, edited=True, shot_cut=False)

        def reset(self):
            pass

    def source(path):
        def read(t):
            if path == "broken":
                return []
            return [(i, i / 30, np.full((8, 16, 3), i, np.uint8)) for i in range(round(t * 30), 12)]

        return SimpleNamespace(path=path, label=path, fps=30, duration=.45, frames=12,
                               frame_duration=1/30, has_audio=True, open=read)

    class TestClock(WallClock):
        def set_muted(self, on):
            self.muted = on

    monkeypatch.setattr(engine, "FileSource", source)
    monkeypatch.setattr(engine, "build_pipeline", lambda *a, **kw: Pipe())
    monkeypatch.setattr(engine, "make_clock", lambda *a, **kw: TestClock())
    yield gate, calls
    gate.set()


def test_cold_start_holds_the_clock_and_pause_cancels_pending_start(sources):
    gate, calls = sources
    gate.clear()
    p = engine.PlaybackEngine()
    try:
        p.open("game")
        p.play()
        _poll(p, lambda: len(calls) > 0)
        assert p.playing and p.buffering and not p.clock.playing and p.position() == 0
        p.pause()
        gate.set()
        _poll(p, lambda: p.current is not None)
        assert p.current.index == 0 and not p.playing
        p.play()
        _poll(p, lambda: p.clock.playing)
        p.seek(99, playing=True)
        assert p.display_position() == pytest.approx(11/30)
        _poll(p, lambda: p.finished)
        assert p.current.index == 11 and not p.playing
        assert p.current.generation == p.gen
    finally:
        gate.set()
        p.close()


def test_export_file_plays_once_without_double_processing_or_lost_mute(sources):
    _, calls = sources
    p = engine.PlaybackEngine()
    try:
        p.set_muted(True)
        p.open("render", rendered=True)
        assert p.clock.muted
        p.play()
        _poll(p, lambda: p.current is not None)
        assert p.current.index == 0 and p.current.result is None
        _poll(p, lambda: p.finished)
        assert not calls
        p.open("game")
        _poll(p, lambda: p.current is not None)
        assert calls and p.clock.muted and not p.rendered
    finally:
        p.close()


def test_empty_decode_never_runs_clock_and_does_not_poison_next_source(sources):
    p = engine.PlaybackEngine()
    try:
        p.open("broken")
        p.play()
        _poll(p, lambda: p.finished)
        assert p.decode_error and not p.playing
        p.open("game")
        _poll(p, lambda: p.current is not None)
        assert not p.decode_error
    finally:
        p.close()


def test_export_dialog_play_and_return_preserve_source(sources):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    from cleanfeed.app.window import MainWindow

    from .test_app_window import pump

    app = qt.QApplication.instance() or qt.QApplication([])
    w = MainWindow(enable_audio=False, list_devices=False)
    try:
        w.show()
        assert w.open_path("game")
        w.engine.seek(.2, playing=False)
        assert pump(app, 3, lambda: w.engine.current is not None and w.engine.current.index == 6)
        w.export_dialog()
        dialog = w._export_dialog
        dialog.job = SimpleNamespace(state="done", message="Saved", progress=1., out="render")
        dialog._poll()
        assert dialog.watch_btn.isVisible()
        dialog.watch_btn.click()
        assert w.engine.rendered and w.engine.playing and w.back_btn.isVisible()
        assert not w.cf_toggle.isVisible() and not w.export_action.isEnabled()
        w.back_btn.click()
        assert pump(app, 3, lambda: w.engine.current is not None and w.engine.current.index == 6)
        assert not w.engine.playing and w.source.path == "game"
        w.export_dialog()
        dialog = w._export_dialog
        cancelled = threading.Event()
        dialog.job = SimpleNamespace(state="running", progress=.2, cancel=cancelled.set)
        dialog.reject()
        assert cancelled.is_set() and dialog.isVisible()
        dialog.job.state, dialog.job.message = "cancelled", "Cancelled"
        dialog._poll()
        assert not dialog.isVisible()
    finally:
        w.close()
