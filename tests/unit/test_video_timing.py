"""Exercise the real H.264 muxer on fractional-rate, synthetic frames."""

from __future__ import annotations

import shutil
from fractions import Fraction

import pytest


@pytest.mark.gpu
def test_gpu_mux_preserves_fractional_frame_rate(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("PyNvVideoCodec")
    if not (torch.cuda.is_available() and shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("requires NVIDIA GPU and FFmpeg")

    from cleanfeed.gpu_video import GpuVideoWriter
    from cleanfeed.video import probe

    path = str(tmp_path / "rate.mp4")
    fps = Fraction(60000, 1001)
    writer = GpuVideoWriter(path, 640, 360, fps)
    frame = torch.zeros((360, 640, 3), device="cuda", dtype=torch.uint8)
    for _ in range(120):
        writer.write(frame)
    assert writer.close() == 0
    info = probe(path)
    assert info.frames == 120
    assert info.fps == fps
