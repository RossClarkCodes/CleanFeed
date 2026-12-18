"""Neutral board synthesis.

The clean board is modelled in rectified strip coordinates (v = 0 at the board top, 1 at the kick
plate; one strip column per frame column) as a smooth colour field estimated from the pixels that
already look like plain white board. Normalised Gaussian convolution along the board fills the
areas covered by ads with the lighting of their neighbourhood, which keeps the natural horizontal
and vertical shading instead of pasting a flat white graphic. The field is smoothed over time.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import BoardGeometry

STRIP_ROWS = 16
DEFAULT_BOARD_BGR = np.array([228.0, 230.0, 232.0], np.float32)


def sample_strip(frame: np.ndarray, g: BoardGeometry, rows: int = STRIP_ROWS) -> np.ndarray:
    """(rows, width, 3) float32 strip sampled between board_top and kick_top."""
    v = (np.arange(rows, dtype=np.float32) + 0.5) / rows
    ys = g.board_top[None, :].astype(np.float32) + v[:, None] * (g.kick_top - g.board_top)[None, :].astype(
        np.float32)
    xs = np.broadcast_to(np.arange(g.x0, g.x1, dtype=np.float32)[None, :], ys.shape)
    return cv2.remap(frame, xs.copy(), ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


class BoardModel:
    def __init__(self, sigma_frac: float = 0.03, ema: float = 0.25):
        self.sigma_frac = sigma_frac
        self.ema = ema
        self.field: np.ndarray | None = None      # (rows, width, 3), aligned to last geometry columns
        self.x0 = 0

    def reset(self) -> None:
        self.field = None

    def update(self, frame: np.ndarray, g: BoardGeometry, keep_cols: np.ndarray | None = None,
               shift_x: float = 0.0) -> np.ndarray:
        strip = sample_strip(frame, g)
        rows = strip.shape[0]
        hsv = cv2.cvtColor(np.clip(strip, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        lum = hsv[..., 2].astype(np.float32)
        white = (hsv[..., 1] < 45) & (lum > 120)
        if keep_cols is not None:
            white &= ~keep_cols[None, g.x0:g.x1]
        # Rows near the band edges are contaminated by glass / kick-plate blur: estimate the
        # horizontal lighting from the core rows only, and the vertical shading as a per-row gain.
        core = slice(int(0.2 * rows), int(np.ceil(0.85 * rows)))
        wc = white[core].astype(np.float32) * (lum[core] / 255.0) ** 4   # favour clean bright board
        sc = strip[core]
        sigma = max(4.0, self.sigma_frac * frame.shape[1])
        num = cv2.GaussianBlur((sc * wc[..., None]).sum(0, keepdims=True), (0, 0), sigmaX=sigma, sigmaY=0.1)
        den = cv2.GaussianBlur(wc.sum(0, keepdims=True), (0, 0), sigmaX=sigma, sigmaY=0.1)[..., None]
        sel = sc[white[core]]
        glob = np.percentile(sel, 70, axis=0).astype(np.float32) if len(sel) > 50 else DEFAULT_BOARD_BGR
        conf = np.clip(den / (0.2 * max(1, core.stop - core.start)), 0, 1)
        horiz = conf * (num / np.maximum(den, 1e-6)) + (1 - conf) * glob[None, None, :]   # (1, W, 3)
        # per-row gain relative to the core, measured on white pixels, clamped to gentle shading
        gain = np.ones((rows, 1, 1), np.float32)
        ref = float(np.median(lum[core][white[core]])) if white[core].sum() > 50 else None
        if ref:
            for r in range(rows):
                m = white[r]
                if m.sum() > 30:
                    gain[r] = np.median(lum[r][m]) / ref
            gain = np.clip(gain, 0.9, 1.03)
            gain[:, 0, 0] = np.convolve(np.pad(gain[:, 0, 0], 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        field = (horiz * gain).astype(np.float32)
        field = cv2.GaussianBlur(field, (0, 0), sigmaX=2.0, sigmaY=0.1)
        if self.field is not None:
            prev = self._align(self.field, self.x0 + shift_x, g.x0, field.shape[1])
            if prev is not None:
                field = self.ema * field + (1 - self.ema) * prev
        self.field, self.x0 = field, g.x0
        return field

    @staticmethod
    def _align(prev: np.ndarray, prev_x0: float, x0: int, width: int) -> np.ndarray | None:
        src_x = np.arange(width, dtype=np.float32) + (x0 - prev_x0)
        inside = (src_x >= 0) & (src_x <= prev.shape[1] - 1)
        if inside.mean() < 0.5:
            return None
        src_x = np.clip(src_x, 0, prev.shape[1] - 1)
        out = np.empty((prev.shape[0], width, 3), np.float32)
        for c in range(3):
            for r in range(prev.shape[0]):
                out[r, :, c] = np.interp(src_x, np.arange(prev.shape[1]), prev[r, :, c])
        return out


def render(frame: np.ndarray, g: BoardGeometry, field: np.ndarray, keep: np.ndarray,
           feather_frac: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Composite the synthetic board into the band. Returns (output, edit_alpha uint8 0..255).

    Edit alpha ramps up over a short distance inside the band edges (so the board meets the glass
    and kick plate the way a real, slightly blurred broadcast edge does), is 0 on the keep mask,
    and 0 everywhere outside the band, so untouched pixels stay bit-exact.
    """
    h, w = frame.shape[:2]
    out = frame.copy()
    if g.width <= 0:
        return out, np.zeros((h, w), np.uint8)
    y_lo = int(max(0, np.floor(g.board_top.min())))
    y_hi = int(min(h, np.ceil(g.kick_top.max()) + 1))
    if y_hi <= y_lo:
        return out, np.zeros((h, w), np.uint8)
    ys = np.arange(y_lo, y_hi, dtype=np.float32)[:, None]
    top = g.board_top[None, :].astype(np.float32)
    bot = g.kick_top[None, :].astype(np.float32)
    # pixel row y covers [y-0.5, y+0.5]; coverage of [top, bot]
    cov = np.clip(np.minimum(ys + 0.5, bot) - np.maximum(ys - 0.5, top), 0, 1)
    ramp = np.maximum(1.0, feather_frac * (bot - top))
    edge = np.clip(np.minimum(ys - top, bot - ys) / ramp, 0, 1)
    alpha = cov * np.maximum(edge, 0.25 * (cov > 0)) * (keep[y_lo:y_hi, g.x0:g.x1] == 0)
    # synthetic board via strip lookup
    v = np.clip((ys - top) / np.maximum(bot - top, 1e-3), 0, 1) * field.shape[0] - 0.5
    map_y = np.clip(v, 0, field.shape[0] - 1).astype(np.float32)
    map_x = np.broadcast_to(np.arange(g.width, dtype=np.float32)[None, :], map_y.shape).copy()
    synth = cv2.remap(field, map_x, map_y, cv2.INTER_LINEAR)
    roi = out[y_lo:y_hi, g.x0:g.x1].astype(np.float32)
    a = alpha[..., None]
    blended = np.clip(np.round(a * synth + (1 - a) * roi), 0, 255).astype(np.uint8)
    region = out[y_lo:y_hi, g.x0:g.x1]
    sel = alpha > 0
    region[sel] = blended[sel]
    alpha_full = np.zeros((h, w), np.uint8)
    alpha_full[y_lo:y_hi, g.x0:g.x1] = np.round(alpha * 255).astype(np.uint8)
    return out, alpha_full
