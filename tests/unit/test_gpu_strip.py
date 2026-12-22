"""The fast sampler must deliver identical foreground model inputs."""

import numpy as np
import pytest

from cleanfeed import gpu
from cleanfeed.frames import _SAMPLE_STRIP, GpuFrame
from cleanfeed.geometry import BoardGeometry


@pytest.mark.gpu
@pytest.mark.parametrize("h,w", [(720, 1280), (1080, 1920), (413, 767)])
def test_strip_matches_grid_sample(monkeypatch, h, w):
    torch = pytest.importorskip("torch")
    if not gpu.available():
        pytest.skip("NVIDIA GPU required")
    rng = np.random.default_rng(46)
    image = torch.as_tensor(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), device="cuda")
    if gpu._load_kernel(image.device, _SAMPLE_STRIP, "sample_strip") is None:
        pytest.skip("Torch build without optional runtime compiler")
    frame = GpuFrame(image)
    cases = []
    for x0, width, rows in ((0, w, 80), (np.int64(19), w - 29, 32), (w - 1, 1, 13)):
        top = rng.uniform(-100, h, width)
        bottom = top + rng.uniform(5, 160, width)
        g = BoardGeometry(x0, x0 + width, bottom, bottom + 4, top, top > 0, 1.)
        actual = frame.sample_strip_t(g, rows)
        assert actual.is_contiguous()
        cases.append((g, rows, actual))

    monkeypatch.setattr(gpu, "_load_kernel", lambda *_: None)
    for g, rows, actual in cases:
        expected = frame.sample_strip_t(g, rows)
        assert torch.equal(actual, expected)
