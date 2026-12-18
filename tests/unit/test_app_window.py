"""Headless smoke tests of the desktop app window (Qt offscreen platform)."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtWidgets import QApplication  # noqa: E402

from cleanfeed.app.modes import Quality, View  # noqa: E402

CLIP = Path(__file__).resolve().parents[2] / "data" / "footage" / "dev" / "synthetic_pan_from_still.mp4"
needs_clip = pytest.mark.skipif(not CLIP.exists() or shutil.which("ffprobe") is None,
                                reason="needs the dev test clip and FFmpeg")


def pump(app, seconds: float, until=None) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.002)
    return until() if until is not None else True


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def window(app):
    from cleanfeed.app.window import MainWindow

    errors = []
    w = MainWindow(enable_audio=False, list_devices=False, error_handler=lambda t, m: errors.append((t, m)))
    w.errors = errors
    w.resize(960, 600)
    w.show()
    yield w
    w.close()


def test_window_constructs_with_start_screen(app, window):
    pump(app, 0.2)
    assert window.start_panel.isVisible()
    assert window.windowTitle() == "CleanFeed"
    assert window.start_panel.source_combo.itemText(0) == "Video file"
    img = window.grab()
    assert img.width() > 0


def test_bad_file_shows_calm_error(app, window, tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    bad.write_bytes(b"this is not a video")
    assert window.open_path(str(bad)) is False
    assert window.open_path(str(tmp_path / "missing.mp4")) is False
    assert len(window.errors) == 2 and all(t == "Can't open this video" for t, _ in window.errors)
    assert window.source is None


@needs_clip
def test_open_play_and_toggle_modes(app, window):
    e = window.engine
    assert window.open_path(str(CLIP))
    assert pump(app, 45, lambda: e.current is not None), "first frame never arrived"
    assert e.current.pts == 0.0 and e.current.image.shape == (1080, 1920, 3)
    assert not window.start_panel.isVisible()
    if e.device != "unavailable":
        assert pump(app, 10, lambda: e.current is not None and e.current.result is not None)

    window.toggle_play()
    assert e.playing
    pump(app, 0.6)
    assert e.current.pts > 0

    for view in (View.SIDE_BY_SIDE, View.ORIGINAL, View.PROCESSED):
        window.set_view(view)
        pump(app, 0.25)
    assert pump(app, 2, lambda: e.current.content == View.PROCESSED)
    window.set_cleanfeed(False)
    assert pump(app, 2, lambda: e.current.content == View.ORIGINAL)
    window.set_cleanfeed(True)
    window.set_mode(Quality.PERFORMANCE)
    window.set_peek(True)
    pump(app, 0.3)
    window.set_peek(False)
    window.set_diagnostics(True)
    pump(app, 0.5)
    window.grab()                       # paints the diagnostics overlay
    window.set_diagnostics(False)
    window.set_mode(Quality.QUALITY)
    window.seek_relative(-5)
    pump(app, 0.5)
    window.toggle_play()
    assert not e.playing
    window.set_view(View.SIDE_BY_SIDE)  # while paused: re-decodes the frame on screen
    assert pump(app, 5, lambda: e.current.content == View.SIDE_BY_SIDE)
    window.toggle_fullscreen()
    pump(app, 0.1)
    window.toggle_fullscreen()
    assert e.pipeline_error is None, e.pipeline_error
    st = e.stats()
    assert st.dropped_total >= 0
