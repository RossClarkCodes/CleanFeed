"""App export: ~1 s of the dev clip through the engine, audio copied."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cleanfeed.app.export import ExportJob

CLIP = Path(__file__).resolve().parents[2] / "data" / "footage" / "dev" / "synthetic_pan_from_still.mp4"
pytestmark = pytest.mark.skipif(not CLIP.exists() or shutil.which("ffprobe") is None,
                                reason="needs the dev test clip and FFmpeg")


def streams(path: Path) -> dict[str, dict]:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


@pytest.mark.parametrize("sbs", [False, True])
def test_export_one_second_has_video_and_audio(tmp_path, sbs):
    out = tmp_path / ("sbs.mp4" if sbs else "clean.mp4")
    job = ExportJob(str(CLIP), str(out), side_by_side=sbs, start=1.0, duration=1.0)
    job.start()
    job.join(timeout=120)
    assert job.state == "done", job.message
    assert job.done_frames == 60 and job.progress == 1.0
    s = streams(out)
    assert {"video", "audio"} <= set(s)
    assert (int(s["video"]["width"]), int(s["video"]["height"])) == (1920, 1080)
    assert abs(float(s["video"]["duration"]) - 1.0) < 0.05
    assert abs(float(s["audio"]["duration"]) - 1.0) < 0.1


def test_export_cancel_removes_partial_file(tmp_path):
    out = tmp_path / "cancelled.mp4"
    job = ExportJob(str(CLIP), str(out))
    job.cancel()                        # cancelled before the first frame
    job.start()
    job.join(timeout=120)
    assert job.state == "cancelled"
    assert not out.exists()
