"""CUDA compositing (PyTorch). Optional: the engine falls back to the CPU path without torch/CUDA.

The frame lives on the GPU for the whole edit: upload once (pinned memory), composite the
synthetic board inside the band with the same alpha model as ``reconstruct.render`` (coverage x
edge feather x not-keep), and download once for encoding/display. Pixels with alpha == 0 are
copied untouched, so the output is bit-exact outside the edit region.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .reconstruct import DIFF_HI, DIFF_LO

try:
    import torch
    import torch.nn.functional as F  # noqa: N812

    HAS_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover - torch missing
    torch = None
    HAS_CUDA = False


def available() -> bool:
    return HAS_CUDA


# One thread per pixel of the ROI. Preserve the original grid_sample align-corners
# round trip, including sub-pixel horizontal interpolation at non-power-of-two widths.
_COMPOSITE = r"""
extern "C" __global__ void composite(
    unsigned char *image, unsigned short *alpha, const float *data, const unsigned char *keep,
    int x0, int y0, int pitch, int width, int rows, int masks, double feather, double lo, double hi) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || keep[x]) return;
    int y = y0 + blockIdx.y;
    float top = data[x], bottom = data[x+width];
    if (!(y > top && y < bottom)) return;
    float h = bottom - top;
    float vn = fminf(1.f, (y-top)/fmaxf(.001f,h));
    if (masks && keep[(1+min(masks-1,(int)(vn*masks)))*width+x]) return;
    float cov = fminf(1.f, fminf(y+.5f, bottom) - fmaxf(y-.5f, top));
    cov = fmaxf(0.f, 2.f*cov-1.f);
    float a = cov * fminf(1.f, (fminf(y-top,bottom-y)+.5f)/fmaxf(1.f,(float)feather*h));
    float vx = x * (1.f/max(1,width-1)) * 2.f - 1.f;
    float vy = fminf(fmaxf(vn*rows-.5f,0.f),rows-1.f) * (1.f/max(1,rows-1)) * 2.f - 1.f;
    float xx = (vx+1.f)*.5f*(width-1);
    float yy = (vy+1.f)*.5f*(rows-1);
    int left = min((int)xx, width-1), right = min(left+1, width-1);
    int up = min((int)yy, rows-1), down = min(up+1, rows-1);
    float l = left+1-xx, r = xx-left, u = up+1-yy, d = yy-up;
    const float *field = data + 2*width;
    int pixel = y*pitch+x+x0;
    float synth[3], diff = 0.f;
    #pragma unroll
    for (int c=0; c<3; ++c) {
        float value = field[3*(up*width+left)+c] * (l*u);
        value = fmaf(field[3*(up*width+right)+c],r*u,value);
        value = fmaf(field[3*(down*width+left)+c],l*d,value);
        value = fmaf(field[3*(down*width+right)+c],r*d,value);
        synth[c] = value;
        diff = fmaxf(diff,fabsf(image[3*pixel+c]-value));
    }
    float t = fminf(1.f, fmaxf(0.f,(diff-(float)lo)*(1.f/(float)(hi-lo))));
    a = a*t*t*(3.f-2.f*t);
    if (!(a > 0.f)) return;
    #pragma unroll
    for (int c=0; c<3; ++c) {
        float v = a*synth[c] + (1.f-a)*image[3*pixel+c] + .5f;
        image[3*pixel+c] = (unsigned char) fminf(255.f, fmaxf(0.f,v));
    }
    unsigned short halfword;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(halfword) : "f"(a));
    alpha[pixel] = halfword;
}
"""


@lru_cache(maxsize=8)
def _load_kernel(device, source, name):
    """Compile without CUDA Toolkit headers. Older Torch builds use the tensor path."""
    import ctypes as ct

    try:
        from torch.cuda._utils import _cuda_load_module, _get_nvrtc_library

        with torch.cuda.device(device):
            major, minor = torch.cuda.get_device_capability(device)
            lib = _get_nvrtc_library()
            opts = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"--fmad=false")
            prog = ct.c_void_p()
            if lib.nvrtcCreateProgram(ct.byref(prog), source.encode(), b"board.cu", 0, None, None):
                return None
            try:
                if lib.nvrtcCompileProgram(prog, len(opts), opts):
                    return None
                size = ct.c_size_t()
                if lib.nvrtcGetPTXSize(prog, ct.byref(size)):
                    return None
                ptx = ct.create_string_buffer(size.value)
                if lib.nvrtcGetPTX(prog, ptx):
                    return None
            finally:
                lib.nvrtcDestroyProgram(ct.byref(prog))
            return _cuda_load_module(ptx.value, [name])[name]
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError):
        return None


def _compositor_kernel(device):
    return _load_kernel(device, _COMPOSITE, "composite")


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
                  feather_frac: float = 0.035, rgb: bool = False, fg_strip: np.ndarray | None = None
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
        # Raw CUDA input is always a native interleaved uint8 image. Retain
        # torch's general path for strided tensors, keep_px and atypical sizes.
        if (keep_px is None and out.ndim == 3 and out.is_contiguous() and out.dtype == torch.uint8
                and out.shape == (h, w, 3) and out.device == alpha_full.device and out.device.type == "cuda"
                and 0 <= x0 <= w - width and max(h, w) <= 65535 and 3 * w * h < 2**31
                and field.ndim == 3 and 0 < field.shape[0] <= 256 and field.shape[1:] == (width, 3)
                and board_top.shape == kick_top.shape == (width,) and keep_cols.shape == (w,)
                and isinstance(keep_cols, np.ndarray) and keep_cols.dtype == np.bool_
                and (fg_strip is None or (isinstance(fg_strip, np.ndarray) and fg_strip.dtype == np.bool_
                                          and fg_strip.ndim == 2 and fg_strip.shape[1] == width
                                          and 0 < fg_strip.shape[0] <= 256))):
            kernel = _compositor_kernel(out.device)
            if kernel is not None:
                rows = field.shape[0]
                masks = 0 if fg_strip is None else len(fg_strip)
                data = np.empty((2 + rows * 3, width), np.float32)
                data[0], data[1] = board_top, kick_top
                data[2:].reshape(field.shape)[:] = field
                keep = np.empty((1 + masks, width), np.uint8)
                keep[0] = keep_cols[x0:x0 + width]
                if masks:
                    keep[1:] = fg_strip
                with torch.cuda.device(out.device):
                    floats = torch.from_numpy(data).to(out.device, non_blocking=True)
                    flags = torch.from_numpy(keep).to(out.device, non_blocking=True)
                    kernel(grid=((width + 255) // 256, y_hi - y_lo, 1), block=(256, 1, 1),
                           args=[out, alpha_full, floats, flags, int(x0), y_lo, w, width, rows, masks,
                                 float(feather_frac), float(DIFF_LO), float(DIFF_HI)])
                return out, alpha_full
        top = torch.as_tensor(board_top, device=self.dev, dtype=torch.float32)[None, :]
        bot = torch.as_tensor(kick_top, device=self.dev, dtype=torch.float32)[None, :]
        ys = torch.arange(y_lo, y_hi, device=self.dev, dtype=torch.float32)[:, None]
        cov = (torch.minimum(ys + 0.5, bot) - torch.maximum(ys - 0.5, top)).clamp(0, 1)
        ramp = (feather_frac * (bot - top)).clamp(min=1.0)
        cov = (2 * cov - 1).clamp(min=0)
        edge = ((torch.minimum(ys - top, bot - ys) + 0.5) / ramp).clamp(0, 1)
        alpha = cov * edge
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
        t = ((diff - DIFF_LO) / (DIFF_HI - DIFF_LO)).clamp(0, 1)
        alpha = alpha * t * t * (3 - 2 * t)
        a = alpha[..., None]
        blended = (a * synth + (1 - a) * roi + 0.5).clamp(0, 255).to(torch.uint8)
        sel = (alpha > 0)[..., None]
        out[y_lo:y_hi, x0:x0 + width] = torch.where(sel, blended, out[y_lo:y_hi, x0:x0 + width])
        alpha_full[y_lo:y_hi, x0:x0 + width] = alpha.half()
        return out, alpha_full
