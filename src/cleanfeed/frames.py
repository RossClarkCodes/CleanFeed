"""Frame access abstraction so the same analysis code runs on CPU (numpy BGR) or GPU (torch RGB).

Analysis needs only a few things from the full-resolution frame: a downscaled copy, a handful of
point samples along the kick plate, and a thin board strip. On the GPU those are computed there
and only the small results cross to the CPU; the full frame never leaves the GPU.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import BoardGeometry, downscale

# Read only the four neighbouring RGB pixels per sample, without allocating a
# full-resolution float image or coordinate grid. Preserve the round trip via
# [-1, 1] and the multiply-add order of CUDA grid_sample (align_corners=True).
_SAMPLE_STRIP = r"""
extern "C" __global__ void sample_strip(
    const unsigned char *image, const float *rails, float *strip,
    int w, int h, int x0, int width, int rows) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    int y = blockIdx.y;
    float v = (y + .5f) * (1.f / rows);
    float sy = rails[x] + v * (rails[width+x] - rails[x]);
    float gx = (x0 + x) * (1.f / (w-1)) * 2.f - 1.f;
    float gy = sy * (1.f / (h-1)) * 2.f - 1.f;
    float xx = fminf(w-1.f, fmaxf(0.f, (gx+1.f)*.5f*(w-1)));
    float yy = fminf(h-1.f, fmaxf(0.f, (gy+1.f)*.5f*(h-1)));
    int left = (int)xx, right = min(left+1, w-1);
    int up = (int)yy, down = min(up+1, h-1);
    float l = left+1-xx, r = xx-left, u = up+1-yy, d = yy-up;
    #pragma unroll
    for (int c=0; c<3; ++c) {
        float value = image[3*(up*w+left)+c] * (l*u);
        value = fmaf(image[3*(up*w+right)+c], r*u, value);
        value = fmaf(image[3*(down*w+left)+c], l*d, value);
        value = fmaf(image[3*(down*w+right)+c], r*d, value);
        strip[((2-c)*rows+y)*width+x] = value;
    }
}
"""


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
        # At 720p and 1080p each thumbnail sample covers an exact 2x2 or
        # 3x3 rectangle. Fixed pooling avoids adaptive bin calculations.
        factor = self.width // det_width
        if factor in (2, 3) and self.width == factor * det_width and self.height == factor * h:
            y = self._F.avg_pool2d(x, factor, stride=factor)
        else:
            y = self._F.interpolate(x, size=(h, det_width), mode="area")
        y = (y[0].permute(1, 2, 0) + 0.5).clamp(0, 255).to(self._torch.uint8)
        # For channels-last inputs, pooling can still return planar rows.
        # Repack on the GPU to avoid a second CPU-side thumbnail copy.
        return y.flip(-1).contiguous().cpu().numpy()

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
        if (dev.type == "cuda" and self.rgb.dtype == t.uint8 and self.rgb.is_contiguous()
                and self.rgb.shape == (self.height, self.width, 3)
                and 1 < self.height <= 65535 and 1 < self.width <= 65535
                and 3 * self.height * self.width < 2**31 and 0 < rows <= 256
                and 0 <= g.x0 < g.x1 <= self.width and g.board_top.shape == g.kick_top.shape == (g.width,)):
            from .gpu import _load_kernel

            kernel = _load_kernel(dev, _SAMPLE_STRIP, "sample_strip")
            if kernel is not None:
                rails = np.empty((2, g.width), np.float32)
                rails[0], rails[1] = g.board_top, g.kick_top
                if np.isfinite(rails).all():
                    with t.cuda.device(dev):
                        bounds = t.from_numpy(rails).to(dev, non_blocking=True)
                        strip = t.empty((3, rows, g.width), device=dev, dtype=t.float32)
                        kernel(grid=((int(g.width) + 255) // 256, int(rows), 1), block=(256, 1, 1),
                               args=[self.rgb, bounds, strip, self.width, self.height,
                                     int(g.x0), int(g.width), int(rows)])
                    return strip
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
