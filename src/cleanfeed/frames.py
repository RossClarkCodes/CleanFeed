"""Frame access abstraction so the same analysis code runs on CPU (numpy BGR) or GPU (torch RGB).

Analysis needs only a few things from the full-resolution frame: a downscaled copy, a handful of
point samples along the kick plate, and a thin board strip. On the GPU those are computed there
and only the small results cross to the CPU; the full frame never leaves the GPU.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import BoardGeometry, downscale


class CpuFrame:
    """Wraps an HxWx3 uint8 BGR numpy frame."""

    def __init__(self, bgr: np.ndarray):
        self.bgr = bgr
        self.height, self.width = bgr.shape[:2]

    def small(self, det_width: int) -> np.ndarray:
        return downscale(self.bgr, det_width)

    def sample_points(self, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        """(k, N) integer coords -> (k, N, 3) uint8 BGR."""
        return self.bgr[ys, xs]

    def sample_strip(self, g: BoardGeometry, rows: int) -> np.ndarray:
        v = (np.arange(rows, dtype=np.float32) + 0.5) / rows
        ys = g.board_top[None, :].astype(np.float32) + v[:, None] * (g.kick_top - g.board_top)[None, :].astype(np.float32)
        xs = np.broadcast_to(np.arange(g.x0, g.x1, dtype=np.float32)[None, :], ys.shape).copy()
        return cv2.remap(self.bgr, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


class GpuFrame:
    """Wraps an HxWx3 uint8 RGB CUDA tensor (decoder output layout)."""

    def __init__(self, rgb):  # torch.Tensor
        import torch
        import torch.nn.functional as F  # noqa: N812

        self._torch, self._F = torch, F
        self.rgb = rgb
        self.height, self.width = int(rgb.shape[0]), int(rgb.shape[1])

    def small(self, det_width: int) -> np.ndarray:
        h = max(1, round(self.height * det_width / self.width))
        x = self.rgb.permute(2, 0, 1)[None].float()
        y = self._F.interpolate(x, size=(h, det_width), mode="area")
        y = (y[0].permute(1, 2, 0) + 0.5).clamp(0, 255).to(self._torch.uint8)
        return np.ascontiguousarray(y.flip(-1).cpu().numpy())          # -> BGR numpy

    def sample_points(self, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        t = self._torch
        yy = t.as_tensor(np.ascontiguousarray(ys), device=self.rgb.device, dtype=t.long)
        xx = t.as_tensor(np.ascontiguousarray(xs), device=self.rgb.device, dtype=t.long)
        return self.rgb[yy, xx].flip(-1).cpu().numpy()

    def sample_strip(self, g: BoardGeometry, rows: int) -> np.ndarray:
        return self.sample_strip_t(g, rows).permute(1, 2, 0).cpu().numpy()

    def sample_strip_t(self, g: BoardGeometry, rows: int):
        """(3, rows, W) float32 BGR CUDA tensor."""
        t = self._torch
        dev = self.rgb.device
        v = (t.arange(rows, device=dev, dtype=t.float32) + 0.5) / rows
        top = t.as_tensor(g.board_top, device=dev, dtype=t.float32)
        bot = t.as_tensor(g.kick_top, device=dev, dtype=t.float32)
        ys = top[None, :] + v[:, None] * (bot - top)[None, :]
        xs = t.arange(g.x0, g.x1, device=dev, dtype=t.float32)[None, :].expand_as(ys)
        gx = xs / max(self.width - 1, 1) * 2 - 1
        gy = ys / max(self.height - 1, 1) * 2 - 1
        grid = t.stack([gx, gy], -1)[None]
        img = self.rgb.permute(2, 0, 1)[None].float()
        s = self._F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return s[0].flip(0).contiguous()                                 # RGB -> BGR channel order
