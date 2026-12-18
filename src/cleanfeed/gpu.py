"""CUDA compositing (PyTorch). Optional: the engine falls back to the CPU path without torch/CUDA.

The frame lives on the GPU for the whole edit: upload once (pinned memory), composite the
synthetic board inside the band with the same alpha model as ``reconstruct.render`` (coverage x
edge feather x not-keep), and download once for encoding/display. Pixels with alpha == 0 are
copied untouched, so the output is bit-exact outside the edit region.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn.functional as F  # noqa: N812

    HAS_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover - torch missing
    torch = None
    HAS_CUDA = False


def available() -> bool:
    return HAS_CUDA


class GpuCompositor:
    def __init__(self, device: str = "cuda"):
        if not HAS_CUDA:
            raise RuntimeError("CUDA not available")
        self.dev = torch.device(device)
        self._pin_in: torch.Tensor | None = None
        self._pin_out: torch.Tensor | None = None
        self.stream = torch.cuda.Stream()

    def _pinned(self, shape: tuple[int, ...], which: str) -> torch.Tensor:
        cur = self._pin_in if which == "in" else self._pin_out
        if cur is None or tuple(cur.shape) != shape:
            cur = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
            if which == "in":
                self._pin_in = cur
            else:
                self._pin_out = cur
        return cur

    def upload(self, frame: np.ndarray) -> torch.Tensor:
        pin = self._pinned(frame.shape, "in")
        pin.numpy()[...] = frame
        return pin.to(self.dev, non_blocking=True)

    def download(self, t: torch.Tensor) -> np.ndarray:
        pin = self._pinned(tuple(t.shape), "out")
        pin.copy_(t, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return pin.numpy().copy()

    def composite(self, frame_gpu: torch.Tensor, x0: int, board_top: np.ndarray, kick_top: np.ndarray,
                  field: np.ndarray, keep_cols: np.ndarray, keep_px: torch.Tensor | None = None,
                  feather_frac: float = 0.08, rgb: bool = False, fg_strip: np.ndarray | None = None
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (output uint8 HxWx3, alpha float HxW) on the GPU.

        ``field`` is BGR (OpenCV convention); pass ``rgb=True`` when the frame tensor is RGB.
        """
        if rgb:
            field = field[..., ::-1]
        h, w = frame_gpu.shape[:2]
        width = len(board_top)
        out = frame_gpu.clone()
        alpha_full = torch.zeros((h, w), device=self.dev, dtype=torch.float16)
        if width <= 0:
            return out, alpha_full
        y_lo = int(max(0, np.floor(board_top.min())))
        y_hi = int(min(h, np.ceil(kick_top.max()) + 1))
        if y_hi <= y_lo:
            return out, alpha_full
        top = torch.as_tensor(board_top, device=self.dev, dtype=torch.float32)[None, :]
        bot = torch.as_tensor(kick_top, device=self.dev, dtype=torch.float32)[None, :]
        ys = torch.arange(y_lo, y_hi, device=self.dev, dtype=torch.float32)[:, None]
        cov = (torch.minimum(ys + 0.5, bot) - torch.maximum(ys - 0.5, top)).clamp(0, 1)
        ramp = (feather_frac * (bot - top)).clamp(min=1.0)
        edge = (torch.minimum(ys - top, bot - ys) / ramp).clamp(0, 1)
        alpha = cov * torch.maximum(edge, 0.25 * (cov > 0).float())
        kc = torch.as_tensor(keep_cols[x0:x0 + width], device=self.dev)
        alpha = alpha * (~kc)[None, :].float()
        if keep_px is not None:
            alpha = alpha * (keep_px[y_lo:y_hi, x0:x0 + width] == 0).float()
        # synthetic board: sample the (rows, width, 3) field at v = (y-top)/(bot-top)
        rows = field.shape[0]
        fld = torch.as_tensor(np.ascontiguousarray(field), device=self.dev, dtype=torch.float32).permute(2, 0, 1)[None]  # 1,3,R,W
        vn = ((ys - top) / (bot - top).clamp(min=1e-3)).clamp(0, 1)
        if fg_strip is not None:
            fs = torch.as_tensor(fg_strip, device=self.dev)
            fr = (vn * fs.shape[0]).long().clamp(max=fs.shape[0] - 1)
            alpha = alpha * (~fs[fr, torch.arange(width, device=self.dev)[None, :]]).float()
        v = vn * rows - 0.5
        gy = (v.clamp(0, rows - 1) / max(rows - 1, 1)) * 2 - 1
        gx = (torch.arange(width, device=self.dev, dtype=torch.float32) / max(width - 1, 1)) * 2 - 1
        grid = torch.stack(torch.broadcast_tensors(gx[None, :], gy), dim=-1)[None]          # 1,Hr,W,2
        synth = F.grid_sample(fld, grid, mode="bilinear", align_corners=True)[0].permute(1, 2, 0)  # Hr,W,3
        roi = out[y_lo:y_hi, x0:x0 + width].float()
        diff = (roi - synth).abs().amax(dim=2)
        t = ((diff - 4.0) / 8.0).clamp(0, 1)                 # same smoothstep(4, 12) as the CPU path
        alpha = alpha * t * t * (3 - 2 * t)
        a = alpha[..., None]
        blended = (a * synth + (1 - a) * roi + 0.5).clamp(0, 255).to(torch.uint8)
        sel = (alpha > 0)[..., None]
        out[y_lo:y_hi, x0:x0 + width] = torch.where(sel, blended, out[y_lo:y_hi, x0:x0 + width])
        alpha_full[y_lo:y_hi, x0:x0 + width] = alpha.half()
        return out, alpha_full
