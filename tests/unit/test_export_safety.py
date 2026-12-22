"""Finalization, interruption and I/O tests using a synthetic fractional-rate recording."""
from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from types import SimpleNamespace

import pytest

from cleanfeed import cli, video
from cleanfeed.app import export


class CopyFrames:
    name = "test"
    device = "cpu"

    def process_stream(self, reader):
        for frame in reader:
            yield frame, SimpleNamespace(output=frame, edited=False, timings_ms={})


@pytest.fixture
def recording(tmp_path, monkeypatch):
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        pytest.skip("requires FFmpeg")
    source = tmp_path / "hockey.mp4"
    # Audio runs out early, so a shortest-stream mux would drop the final play.
    subprocess.run([video.FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=60000/1001:duration=1.1", "-f", "lavfi", "-i",
                    "sine=duration=0.25:sample_rate=48000", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", str(source)], check=True)
    monkeypatch.setattr(export, "build_pipeline", lambda *a, **kw: CopyFrames())
    monkeypatch.setattr(cli, "_build_pipeline", lambda *a, **kw: CopyFrames())
    return str(source)


def test_never_export_over_input_or_comparison(tmp_path, monkeypatch):
    src = tmp_path / "game.mp4"
    src.write_bytes(b"game")
    dest = tmp_path / "new.mp4"
    with pytest.raises(ValueError, match="different"):
        video.check_paths(str(src), [str(src)])
    alias = tmp_path / "alias.mp4"
    # Some Windows sandboxes disallow creating hard links. Simulate an
    # existing destination reporting the same filesystem identity.
    alias.touch()
    with monkeypatch.context() as patch:
        patch.setattr(type(src), "samefile", lambda self, other: self == alias and other == src)
        with pytest.raises(ValueError, match="different"):
            video.check_paths(str(src), [str(alias)])
    with pytest.raises(ValueError, match="different"):
        video.check_paths(str(src), [str(dest), str(dest)])
    assert cli.main(["process", str(src), "-o", str(src)]) != 0
    assert src.read_bytes() == b"game"


def test_invalid_clip_ranges_and_end_clamping():
    info = video.VideoInfo(320, 180, Fraction(60000, 1001), 60, False, "h264")
    for start, duration in [(-1., 1.), (1., 2.), (None, 0.), (None, -1.), (None, 0.001), (float("nan"), None)]:
        with pytest.raises(ValueError):
            video.frame_range(info, start, duration)
    assert video.frame_range(info, 0.5, 10.0) == (30, 30)


@pytest.mark.parametrize("event", ["cancel", "error", "truncated", "missing_audio"])
def test_failure_keeps_destination_and_cleans_temp_files(tmp_path, monkeypatch, recording, event):
    dest = tmp_path / "existing.mp4"
    dest.write_bytes(b"original")
    job = export.ExportJob(recording, str(dest), resident=False, device="cpu")
    if event == "cancel":
        monkeypatch.setattr(job, "_record_progress", lambda elapsed: job.cancel())
    elif event == "error":
        def fail(_):
            raise RuntimeError("simulated interruption")
        monkeypatch.setattr(job, "_record_progress", fail)
    elif event == "truncated":
        normal = CopyFrames.process_stream
        monkeypatch.setattr(CopyFrames, "process_stream", lambda self, reader: iter([next(normal(self, reader))]))
    else:
        probe = video.probe

        def missing_audio(path):
            info = probe(path)
            if path != recording:
                info.has_audio = False
            return info

        monkeypatch.setattr(video, "probe", missing_audio)
    job._run()
    assert job.state == ("cancelled" if event == "cancel" else "error"), job.message
    assert job.progress < 1
    assert dest.read_bytes() == b"original"
    assert not list(tmp_path.glob(".cleanfeed-*"))


def test_short_audio_never_truncates_video_or_comparison(tmp_path, recording):
    dest = str(tmp_path / "clean.mp4")
    compare = str(tmp_path / "compare.mp4")
    assert cli.main(["process", recording, "-o", dest, "--side-by-side", compare, "--no-nvenc", "--no-hwaccel"]) == 0
    for name in [dest, compare]:
        info = video.probe(name)
        assert info.frames == 66 and info.has_audio
        assert info.fps == Fraction(60000, 1001)
    assert not list(tmp_path.glob(".cleanfeed-*"))


def test_partial_export_rounds_to_whole_frames(tmp_path, recording):
    dest = str(tmp_path / "clip.mp4")
    job = export.ExportJob(recording, dest, start=.052, duration=.166, resident=False, device="cpu")
    job._run()
    assert job.state == "done", job.message
    assert job.total_frames == job.done_frames == video.probe(dest).frames == 10
    assert job.progress == 1.


def test_encoder_flush_error_removes_raw_stream(tmp_path):
    pytest.importorskip("torch")
    from cleanfeed.gpu_video import GpuVideoWriter

    def fail():
        raise RuntimeError("encoder stopped")

    writer = object.__new__(GpuVideoWriter)
    path = tmp_path / "temporary.h264"
    writer.es = path.open("wb")
    writer.es_path = str(path)
    writer.enc = SimpleNamespace(EndEncode=fail)
    with pytest.raises(RuntimeError, match="encoder stopped"):
        writer.close()
    assert writer.es.closed and not path.exists()
