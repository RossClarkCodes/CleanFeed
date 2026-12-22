"""Local automatic profiles are specific to one recording and one calibration."""

import json
import os
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cleanfeed import cli, profiles, video
from cleanfeed.app import engine, export, sources


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "REGISTRY", tmp_path / "registry.json")
    recording = tmp_path / "game.mp4"
    recording.write_bytes(b"sample")
    profile = tmp_path / "profiles" / "local.npz"
    profile.parent.mkdir()
    tile = np.full((50, 124, 3), 230, np.uint8)
    cv2.putText(tile, "LOOP", (10, 35), 0, .84, (175, 122, 137), 3, cv2.LINE_AA)
    np.savez_compressed(profile, tile)
    profiles.register(recording, profile)
    return recording, profile


def test_original_only_and_fresh_tracker(registered):
    recording, _ = registered
    another = recording.parent / "copy" / recording.name
    another.parent.mkdir()
    shutil.copy2(recording, another)
    assert profiles.load_registered(another) is None
    assert profiles.load_registered(None) is None
    first = profiles.load_registered(recording)
    assert first is not None and first is not profiles.load_registered(recording)


@pytest.mark.parametrize("changed", ["recording", "mtime", "profile", "absent", "registry", "escape"])
def test_invalid_bindings_are_ignored(registered, changed):
    recording, profile = registered
    if changed == "recording":
        ts = recording.stat().st_mtime_ns
        recording.write_bytes(b"changed")
        os.utime(recording, ns=(ts, ts))
    elif changed == "mtime":
        ts = recording.stat().st_mtime_ns - 10**10
        os.utime(recording, ns=(ts, ts))
    elif changed == "profile":
        profile.write_bytes(b"changed")
    elif changed == "absent":
        profile.unlink()
    elif changed == "registry":
        profiles.REGISTRY.write_text("invalid json")
    else:
        shutil.copy2(profile, recording.parent / profile.name)
        records = json.loads(profiles.REGISTRY.read_text())
        next(iter(records.values()))["profile"] = "../" + profile.name
        profiles.REGISTRY.write_text(json.dumps(records))
    assert profiles.load_registered(recording) is None


def test_cli_default_override_and_opt_out(registered, monkeypatch):
    recording, profile = registered
    explicit = recording.parent / "manual.npz"
    with np.load(profile) as samples:
        np.savez_compressed(explicit, samples["arr_0"], samples["arr_0"])
    monkeypatch.setattr(cli, "cmd_process", lambda args: cli._build_pipeline(args, device="cpu"))
    command = ["process", str(recording), "-o", "ignored.mp4"]
    assert len(cli.main(command).ice.targets) == 1
    assert len(cli.main([*command, "--ice-profile", str(explicit)]).ice.targets) == 2
    assert cli.main([*command, "--no-ice"]).ice is None


def test_preview_resets_on_source_change(registered, monkeypatch):
    recording, _ = registered
    frame = np.zeros((360, 640, 3), np.uint8)
    monkeypatch.setattr(engine, "FileSource", lambda path: SimpleNamespace(
        path=path, fps=60, duration=1, frame_duration=1/60, has_audio=False, open=lambda t: [(0, 0, frame)]))
    player = engine.PlaybackEngine(device="cpu", gpu_resident=False, enable_audio=False)
    try:
        for source, expected in [(recording, True), (recording.with_name("other.mp4"), False)]:
            player.open(str(source))
            assert player.ready_q.get(timeout=5).result is not None
            assert (player.pipe.ice is not None) == expected
    finally:
        player.close()


def test_export_uses_registered_profile(registered, monkeypatch):
    recording, _ = registered
    monkeypatch.setattr(video, "probe", lambda path: SimpleNamespace(fps=60))
    monkeypatch.setattr(sources, "FileSource", lambda path: SimpleNamespace(frames=1))
    job = export.ExportJob(str(recording), "ignored.mp4", resident=False, device="cpu")
    trackers = []
    monkeypatch.setattr(job, "_run_pipes", lambda pipe, info: trackers.append(pipe.ice) is None)
    job._run()
    assert job.state == "done" and trackers[0] is not None
