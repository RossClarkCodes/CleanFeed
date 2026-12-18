"""CUDA (PyTorch) implementation of the ad plate (same algorithm as ``plate.AdPlate``).

Strip, plate and key never leave the GPU, except a tiny grey strip pair used for the sub-pixel
phase-correlation refinement (OpenCV, ~0.5 ms).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from .plate import AdPlate


def _shift(a: torch.Tensor, dx: float, w_out: int) -> torch.Tensor:
    """a: (C, R, W_in) float -> (C, R, w_out). new[..., j] = old[..., j + dx] (linear), zero outside."""
    c, r, w = a.shape
    xs = torch.arange(w_out, device=a.device, dtype=torch.float32) + dx
    gx = xs / max(w - 1, 1) * 2 - 1
    gy = torch.linspace(-1, 1, r, device=a.device) if r > 1 else torch.zeros(1, device=a.device)
    grid = torch.stack(torch.broadcast_tensors(gx[None, :], gy[:, None]), -1)[None]
    return F.grid_sample(a[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]


def _dilate(x: torch.Tensor, kh: int, kw: int) -> torch.Tensor:
    return F.max_pool2d(x[None], (kh, kw), stride=1, padding=(kh // 2, kw // 2))[0]


def _erode(x: torch.Tensor, kh: int, kw: int) -> torch.Tensor:
    return -_dilate(-x, kh, kw)


class GpuAdPlate:
    def __init__(self, ref: AdPlate | None = None):
        ref = ref or AdPlate()
        self.tau, self.tau_white, self.tau_occluded = ref.tau, ref.tau_white, ref.tau_occluded
        self.alpha = ref.alpha
        self.warm_frames, self.adopt_after, self.reset_frac = ref.warm_frames, ref.adopt_after, ref.reset_frac
        self._windows: dict[tuple[int, int], np.ndarray] = {}
        self._tau_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self.reset()

    def reset(self) -> None:
        self.plate: torch.Tensor | None = None      # (3, R, W) float32 BGR
        self.age: torch.Tensor | None = None        # (R, W) float32
        self.miss: torch.Tensor | None = None
        self.clean: torch.Tensor | None = None      # (R, W) float32 0/1, see AdPlate.clean
        self.x0 = 0.0

    def _cold(self, strip: torch.Tensor, x0: int, excl_rows: torch.Tensor) -> tuple[torch.Tensor, bool]:
        _, r, w = strip.shape
        self.plate = strip.clone()
        self.age = torch.ones((r, w), device=strip.device)
        self.miss = torch.zeros((r, w), device=strip.device)
        self.clean = (~excl_rows).float()
        self.x0 = float(x0)
        return torch.zeros((r, w), dtype=torch.bool, device=strip.device), False

    def update(self, strip: torch.Tensor, x0: int, shift_x: float, exclude_cols: np.ndarray | None = None
               ) -> tuple[torch.Tensor, bool]:
        """strip: (3, R, W) float32 BGR CUDA tensor. Returns (fg (R, W) bool CUDA tensor, warm).

        Same algorithm as ``AdPlate.update`` (see there). Written to need exactly two device->host
        syncs per frame, since each sync costs ~0.3-1 ms on Windows (WDDM).
        """
        _, r, w = strip.shape
        dev = strip.device
        excl_np = np.zeros(w, bool) if exclude_cols is None else exclude_cols.astype(bool)
        excl_rows = torch.as_tensor(excl_np, device=dev)[None, :].expand(r, w)
        if self.plate is None or self.plate.shape[1] != r:
            return self._cold(strip, x0, excl_rows)
        dx = float(x0) - (self.x0 + shift_x)
        if w >= 32:
            coarse = _shift(self.plate, dx, w)
            wts = torch.tensor([0.114, 0.587, 0.299], device=dev)[:, None, None]
            g = torch.stack([(coarse * wts).sum(0), (strip * wts).sum(0)]).cpu().numpy()      # sync 1
            win = self._windows.get((w, r))
            if win is None:
                win = self._windows[(w, r)] = cv2.createHanningWindow((w, r), cv2.CV_32F)
            (sx, _sy), resp = cv2.phaseCorrelate(g[0], g[1], win)
            if resp > 0.15 and abs(sx) < 8:
                dx -= sx
        state = _shift(torch.cat([self.plate, self.age[None], self.miss[None], self.clean[None]]), dx, w)
        plate, age, miss, clean = state[:3], state[3], state[4], state[5] > 0.99
        new = age < 0.5
        plate = torch.where(new[None], strip, plate)
        clean = torch.where(new, ~excl_rows, clean)
        lo, hi = _erode(plate, 3, 5), _dilate(plate, 3, 5)
        diff = torch.maximum(strip - hi, lo - strip).amax(0)
        direct = (strip - plate).abs().amax(0)
        diff = torch.where(excl_rows, direct, diff)
        pmin, pmax = plate.amin(0), plate.amax(0)
        plain = _erode(((pmin > 170) & (pmax - pmin < 30)).float()[None], 3, 7)[0] > 0.5
        tau = torch.where(plain, self._tau_white_t(dev), self._tau_t(dev))
        tau = torch.where(excl_rows, tau.clamp(max=self.tau_occluded), tau)
        disagree = (diff > tau) & ~new
        learn = ~disagree & ~(excl_rows & clean)
        clean = clean | (~disagree & ~excl_rows)
        plate = plate + (self.alpha * learn.float())[None] * (strip - plate)
        age = torch.where(disagree, age, (age + 1).clamp(max=1000))
        miss = torch.where(disagree, miss + 1, torch.zeros_like(miss))
        adopt = miss > self.adopt_after
        plate = torch.where(adopt[None], strip, plate)
        age = torch.where(adopt, torch.ones_like(age), age)
        miss = torch.where(adopt, torch.zeros_like(miss), miss)
        clean = torch.where(adopt, ~excl_rows, clean)
        trusted = age >= self.warm_frames
        ok = (~excl_rows).float()
        frac_t = (disagree.float() * ok).sum() / ok.sum().clamp(min=1)
        frac, trusted_frac = torch.stack([frac_t, trusted.float().mean()]).tolist()               # sync 2
        if frac > self.reset_frac:
            return self._cold(strip, x0, excl_rows)
        self.plate, self.age, self.miss, self.clean, self.x0 = plate, age, miss, clean.float(), float(x0)
        fg = _dilate((disagree | ~trusted | (excl_rows & ~clean)).float()[None], 3, 5)[0] > 0.5
        return fg, trusted_frac > 0.6

    def _tau_t(self, dev):
        if self._tau_cache is None:
            self._tau_cache = (torch.tensor(self.tau, device=dev), torch.tensor(self.tau_white, device=dev))
        return self._tau_cache[0]

    def _tau_white_t(self, dev):
        self._tau_t(dev)
        return self._tau_cache[1]
