"""Output timestamps alone cannot catch stale or partially copied surfaces."""
import shutil
from fractions import Fraction

import cv2
import numpy as np
import pytest


@pytest.mark.gpu
def test_nvenc_preserves_every_frame_across_all_scanlines(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("PyNvVideoCodec")
    if not (torch.cuda.is_available() and shutil.which("ffmpeg")):
        pytest.skip("requires NVENC and FFmpeg")
    from cleanfeed.gpu_video import GpuVideoWriter

    path = str(tmp_path / "numbered.mp4")
    writer = GpuVideoWriter(path, 1280, 720, Fraction(60000, 1001))
    # Eight vertical bit bars repeated on every row, permuted to change many
    # bars per frame. Read well inside each one to tolerate compression.
    patterns = np.arange(192) * 113 % 256
    expected = (patterns[:, None] >> np.arange(8)) & 1
    tiles = torch.as_tensor(expected * 180 + 36, device="cuda", dtype=torch.uint8)
    for row in tiles:
        frame = row.repeat_interleave(160)[None, :, None].expand(720, 1280, 3).contiguous()
        writer.write(frame)
    assert writer.close() == 0
    reader = cv2.VideoCapture(path)
    try:
        for i, bits in enumerate(expected):
            ok, image = reader.read()
            assert ok
            assert np.all((image[:, 80::160, 1] > 128) == bits[None, :]), i
        assert not reader.read()[0]
    finally:
        reader.release()
