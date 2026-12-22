"""Parity of the optional fused board renderer with the general torch path."""

import numpy as np
import pytest

from cleanfeed import gpu


@pytest.mark.gpu
@pytest.mark.parametrize("rgb,masked", [(False, False), (True, True)])
def test_fused_board_matches_tensor_operations(monkeypatch, rgb, masked):
    torch = pytest.importorskip("torch")
    if not gpu.available():
        pytest.skip("NVIDIA GPU required")
    comp = gpu.GpuCompositor()
    rng = np.random.default_rng(1412)
    h, w = 257, 676
    frame = torch.as_tensor(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), device="cuda")
    if gpu._compositor_kernel(frame.device) is None:
        pytest.skip("Torch build without optional runtime compiler")
    cases = []
    for width, x in ((643, 17), (1, 0), (w, 0)):
        top = np.linspace(-22., 220., width)
        bottom = top + 55.25
        field = rng.uniform(120, 228, (16, width, 3)).astype(np.float32)
        cols = rng.random(w) < .05
        fg = (rng.random((32, width)) < .16) if masked else None
        args = (frame, x, top, bottom, field, cols)
        output, alpha = comp.composite(*args, rgb=rgb, fg_strip=fg)
        cases.append((args, fg, output, alpha))

    if masked:
        # The legacy ad-plate pipeline already has a CUDA mask.
        args, fg, _, _ = cases[0]
        device_mask = torch.as_tensor(fg, device=frame.device)
        result = comp.composite(*args, rgb=rgb, fg_strip=device_mask)
        cases.append((args, fg, *result))

    monkeypatch.setattr(gpu, "_compositor_kernel", lambda device: None)
    for args, fg, output, alpha in cases:
        expected, opacity = comp.composite(*args, rgb=rgb, fg_strip=fg)
        torch.testing.assert_close(output, expected, atol=1, rtol=0)
        torch.testing.assert_close(alpha, opacity, atol=.0005, rtol=0)
        assert torch.equal(output[opacity == 0], frame[opacity == 0])
        assert torch.equal(output[:, args[-1]], frame[:, args[-1]])


@pytest.mark.gpu
@pytest.mark.parametrize("height,width", [(720, 1280), (1080, 1920), (721, 1280), (718, 1279)])
def test_resident_thumbnail_matches_area_resize(height, width):
    torch = pytest.importorskip("torch")
    if not gpu.available():
        pytest.skip("NVIDIA GPU required")
    from cleanfeed.frames import GpuFrame

    data = np.random.default_rng(42).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    image = torch.as_tensor(data, device="cuda")
    shape = (round(height * 640 / width), 640)
    y = torch.nn.functional.interpolate(image.permute(2, 0, 1)[None].float(), shape, mode="area")
    expected = (y[0].permute(1, 2, 0) + .5).clamp(0, 255).to(torch.uint8).flip(-1)
    np.testing.assert_array_equal(GpuFrame(image).small(640), expected.cpu().numpy())
