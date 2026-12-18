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

    def update(self, frame, g: BoardGeometry, keep_cols: np.ndarray | None = None,
               shift_x: float = 0.0, strip: np.ndarray | None = None) -> np.ndarray:
        """``frame``: BGR numpy array or a frame accessor with sample_strip (cleanfeed.frames).

        ``strip``: optional precomputed (k*STRIP_ROWS, W, 3) strip; it is box-averaged down.
        """
        if strip is not None and strip.shape[0] % STRIP_ROWS == 0:
            k = strip.shape[0] // STRIP_ROWS
            strip = strip.reshape(STRIP_ROWS, k, strip.shape[1], 3).mean(axis=1)
        elif isinstance(frame, np.ndarray):
            strip = sample_strip(frame, g)
        else:
            strip = frame.sample_strip(g, STRIP_ROWS)
        width = frame.shape[1] if isinstance(frame, np.ndarray) else frame.width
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
        sigma = max(4.0, self.sigma_frac * width)
        num = cv2.GaussianBlur((sc * wc[..., None]).sum(0, keepdims=True), (0, 0), sigmaX=sigma, sigmaY=0.1)
        den = cv2.GaussianBlur(wc.sum(0, keepdims=True), (0, 0), sigmaX=sigma, sigmaY=0.1)[..., None]
        wcore = white[core]
        n_white = int(wcore.sum())
        glob = (sc[wcore].mean(axis=0).astype(np.float32) if n_white > 50 else DEFAULT_BOARD_BGR)
        conf = np.clip(den / (0.2 * max(1, core.stop - core.start)), 0, 1)
        horiz = conf * (num / np.maximum(den, 1e-6)) + (1 - conf) * glob[None, None, :]   # (1, W, 3)
        # per-row gain relative to the core, measured on white pixels, clamped to gentle shading
        gain = np.ones((rows, 1, 1), np.float32)
        if n_white > 50:
            ref = float(lum[core][wcore].mean())
            cnt = white.sum(axis=1)
            row_mean = (lum * white).sum(axis=1) / np.maximum(cnt, 1)
            g_rows = np.where(cnt > 30, row_mean / ref, 1.0)
            g_rows = np.clip(g_rows, 0.9, 1.03)
            gain[:, 0, 0] = np.convolve(np.pad(g_rows, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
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
        map_x = np.broadcast_to(np.clip(src_x, 0, prev.shape[1] - 1)[None, :], (prev.shape[0], width)).copy()
        map_y = np.broadcast_to(np.arange(prev.shape[0], dtype=np.float32)[:, None], map_x.shape).copy()
        out = cv2.remap(prev, map_x, map_y, cv2.INTER_LINEAR)
        return out


def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


DIFF_LO, DIFF_HI = 4.0, 12.0   # pixels already within ~4 levels of clean board are left untouched


def render(frame: np.ndarray, g: BoardGeometry, field: np.ndarray, keep: np.ndarray,
           feather_frac: float = 0.08, tile: int = 64, fg_strip: np.ndarray | None = None
           ) -> tuple[np.ndarray, np.ndarray]:
    """Composite the synthetic board into the band. Returns (output, edit_alpha uint8 0..255).

    Edit alpha ramps up over a short distance inside the band edges (so the board meets the glass
    and kick plate the way a real, slightly blurred broadcast edge does), is 0 on the keep mask,
    and 0 everywhere outside the band, so untouched pixels stay bit-exact.
    """
    h, w = frame.shape[:2]
    out = frame.copy()
    alpha_full = np.zeros((h, w), np.uint8)
    if g.width <= 0:
        return out, alpha_full
    top_all = g.board_top.astype(np.float32)
    bot_all = g.kick_top.astype(np.float32)
    rows = field.shape[0]
    # Work in narrow column tiles so each tile's row range hugs the (curved) band.
    for c0 in range(0, g.width, tile):
        c1 = min(g.width, c0 + tile)
        top, bot = top_all[None, c0:c1], bot_all[None, c0:c1]
        y_lo = int(max(0, np.floor(top.min())))
        y_hi = int(min(h, np.ceil(bot.max()) + 1))
        if y_hi <= y_lo:
            continue
        x_lo, x_hi = g.x0 + c0, g.x0 + c1
        ys = np.arange(y_lo, y_hi, dtype=np.float32)[:, None]
        # pixel row y covers [y-0.5, y+0.5]; coverage of [top, bot]
        cov = np.clip(np.minimum(ys + 0.5, bot) - np.maximum(ys - 0.5, top), 0, 1)
        ramp = np.maximum(1.0, feather_frac * (bot - top))
        edge = np.clip(np.minimum(ys - top, bot - ys) / ramp, 0, 1)
        alpha = cov * np.maximum(edge, 0.25 * (cov > 0)) * (keep[y_lo:y_hi, x_lo:x_hi] == 0)
        vn = np.clip((ys - top) / np.maximum(bot - top, 1e-3), 0, 1)
        if fg_strip is not None:
            fr = np.minimum((vn * fg_strip.shape[0]).astype(np.int32), fg_strip.shape[0] - 1)
            alpha = alpha * ~fg_strip[fr, np.arange(c0, c1)[None, :]]
        if not (alpha > 0).any():
            continue
        # synthetic board via strip lookup
        map_y = np.clip(vn * rows - 0.5, 0, rows - 1).astype(np.float32)
        map_x = np.broadcast_to(np.arange(c0, c1, dtype=np.float32)[None, :], map_y.shape).copy()
        synth = cv2.remap(field, map_x, map_y, cv2.INTER_LINEAR)
        region = out[y_lo:y_hi, x_lo:x_hi]
        diff = np.abs(region.astype(np.float32) - synth).max(axis=2)
        alpha = alpha * smoothstep(DIFF_LO, DIFF_HI, diff)
        sel = alpha > 0
        if not sel.any():
            continue
        a = alpha[sel][:, None]
        region[sel] = np.clip(a * synth[sel] + (1 - a) * region[sel] + 0.5, 0, 255).astype(np.uint8)
        alpha_full[y_lo:y_hi, x_lo:x_hi] = (alpha * 255 + 0.5).astype(np.uint8)
    return out, alpha_full
