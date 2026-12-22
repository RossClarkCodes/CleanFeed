"""Start-screen export must leave the preview idle and play only a finalized file."""

import os

import pytest


@pytest.mark.parametrize("state", ["done", "cancelled", "error"])
def test_prepare_and_play(monkeypatch, state):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    from cleanfeed.app import engine, export, sources, window

    app = widgets.QApplication.instance() or widgets.QApplication([])
    monkeypatch.setattr(window, "PlaybackEngine", lambda **kw: engine.PlaybackEngine(device="cpu", gpu_resident=False, **kw))
    monkeypatch.setattr(sources, "FileSource", lambda path: None)
    monkeypatch.setattr(widgets.QFileDialog, "getOpenFileName", lambda *args: ("test_game.mp4", ""))
    monkeypatch.setattr(export.ExportJob, "start", lambda self: setattr(self, "state", state))
    played = []
    w = window.MainWindow(enable_audio=False, list_devices=False)
    monkeypatch.setattr(w, "open_render", lambda path: played.append(path) is None)
    try:
        w.show()
        app.processEvents()
        w.start_panel.prepare_button.click()
        d = w._export_dialog
        assert d.autoplay.isChecked() and w.source is None
        d.start_btn.click()
        d._poll()
        assert played == (["test_game_cleanfeed.mp4"] if state == "done" else [])
        if state == "done":
            assert w._return_to == ("test_game.mp4", 0., False)
        d.close()
    finally:
        w.close()


def test_file_chooser_starts_in_local_recordings_folder(monkeypatch, tmp_path):
    from cleanfeed import profiles

    monkeypatch.setattr(profiles, "REGISTRY", tmp_path / "missing.json")
    assert profiles.recording_directory() == os.getcwd()
    monkeypatch.setattr(profiles, "_read", lambda: {str(tmp_path / "game.mp4"): {}})
    assert profiles.recording_directory() == str(tmp_path)
