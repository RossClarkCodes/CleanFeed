"""Neutral board synthesis.

The clean board is modelled in rectified strip coordinates (v = 0 at the board top, 1 at the kick
plate; one strip column per frame column) as a smooth colour field estimated from the pixels that
already look like plain white board. Normalised smoothing along the board fills the
areas covered by ads with the lighting of their neighbourhood, which keeps the natural horizontal
and vertical shading instead of pasting a flat white graphic. The field is smoothed over time.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import BoardGeometry

STRIP_ROWS = 16
DEFAULT_BOARD_BGR = np.array([208.0, 209.0, 210.0], np.float32)


def sample_strip(frame: np.ndarray, g: BoardGeometry, rows: int = STRIP_ROWS) -> np.ndarray:
    """(rows, width, 3) float32 strip sampled between board_top and kick_top."""
    v = (np.arange(rows, dtype=np.float32) + 0.5) / rows
    ys = g.board_top[None, :].astype(np.float32) + v[:, None] * (g.kick_top - g.board_top)[None, :].astype(
        np.float32)
    xs = np.broadcast_to(np.arange(g.x0, g.x1, dtype=np.float32)[None, :], ys.shape)
    return cv2.remap(frame, xs.copy(), ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


class BoardModel:
    def __init__(self, sigma_frac: float = 0.03, ema: float = 0.125):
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
            strip = cv2.resize(strip, (strip.shape[1], STRIP_ROWS), interpolation=cv2.INTER_AREA)
        elif isinstance(frame, np.ndarray):
            strip = sample_strip(frame, g)
        else:
            strip = frame.sample_strip(g, STRIP_ROWS)
        width = frame.shape[1] if isinstance(frame, np.ndarray) else frame.width
        rows = strip.shape[0]
        values = cv2.convertScaleAbs(strip)
        hsv = cv2.cvtColor(values, cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 1] < 32) & (hsv[..., 2] > 133)).astype(np.uint8)
        if keep_cols is not None:
            white[:, keep_cols[g.x0:g.x1].astype(bool, copy=False)] = 0
        # Faded edges around lettering often pass a white/grey colour test.
        # Require that a patch is quiet before using it to light the board.
        kernel = np.ones((2, 5), np.uint8)
        white = cv2.erode(white, kernel)
        core = slice(int(0.2 * rows), int(np.ceil(0.85 * rows)))
        # A coloured panel with white text may offer almost no real surface.
        sparse = white[core].mean() < .14
        lum = cv2.cvtColor(values, cv2.COLOR_BGR2GRAY)
        span = cv2.morphologyEx(lum, cv2.MORPH_GRADIENT, kernel)
        white[span > 15] = 0
        sparse = sparse or white[core].mean() < .05
        if sparse:
            gain = np.linspace(1.025, .965, rows, dtype=np.float32)
            field = np.broadcast_to(gain[:, None, None] * DEFAULT_BOARD_BGR, strip.shape).copy()
        else:
            sc = strip[core].astype(np.float32, copy=False)
            wc = white[core].astype(np.float32)
            glob = np.array(cv2.mean(sc, mask=white[core])[:3], np.float32)
            # Estimate horizontal lighting on the interior rows only.
            sigma = max(4.0, self.sigma_frac * width)
            num = cv2.reduce(sc * wc[..., None], 0, cv2.REDUCE_SUM)
            den = cv2.reduce(wc, 0, cv2.REDUCE_SUM)
            # Three box passes approximate the Gaussian at constant cost per
            # column. Smooth colour and weight together, then normalise. A
            # weak global prior keeps isolated dark gaps from casting shadows.
            ws = 2 * round(sigma) + 1
            data = np.concatenate((num, den[..., None]), axis=2)
            for _ in range(3):
                data = cv2.blur(data, (ws, 1))
            num, den = data[:, :, :3], data[:, :, 3:]
            prior = .1 * len(sc)
            horiz = (num + prior * glob) / (den + prior)

            # Estimate the vertical gradient relative to that local lighting,
            # so unevenly spaced gaps in the print do not bias entire rows.
            level = cv2.cvtColor(horiz, cv2.COLOR_BGR2GRAY)
            counts = white.sum(axis=1)
            delta = ((lum - level) * white).sum(axis=1) / np.maximum(counts, 1)
            delta = np.clip(delta, -10, 10) * np.minimum(1, counts / (0.08 * g.width))
            shade = np.convolve(np.pad(delta, 1, mode="edge"), [.25, .5, .25], "valid")
            field = horiz + shade.astype(np.float32)[:, None, None]
        if self.field is not None:
            prev = self._align(self.field, self.x0 + shift_x, g.x0, field.shape[1])
            if prev is not None:
                # Newly revealed board has no history. Repeating the old edge
                # here would drag a dark or tinted panel along during a pan.
                src_x = np.arange(field.shape[1]) + g.x0 - self.x0 - shift_x
                seen = (src_x >= 0) & (src_x <= self.field.shape[1] - 1)
                # Unseen columns are replaced below, so the blend can be
                # contiguous over the full strip.
                if sparse:
                    field = prev
                else:
                    # A change of advertiser can temporarily replace nearly
                    # every lighting sample. Limit its effect on the white
                    # surface, including the edges newly revealed by a pan.
                    delta = np.clip(field - prev, -6., 6.)
                    field = prev + self.ema * delta
                if not seen.all():
                    # One local estimate per side. Avoid pulling a coloured
                    # ad from one end of the rink to the other.
                    lo, hi = np.flatnonzero(seen)[[0, -1]]
                    if lo:
                        field[:, :lo] = field[:, lo:lo + 1]
                    if hi + 1 < field.shape[1]:
                        field[:, hi + 1:] = field[:, hi:hi + 1]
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


DIFF_LO, DIFF_HI = 1.0, 4.0


def render(frame: np.ndarray, g: BoardGeometry, field: np.ndarray, keep: np.ndarray,
           feather_frac: float = 0.035, tile: int = 128, fg_strip: np.ndarray | None = None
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
        alpha = cov * edge * (keep[y_lo:y_hi, x_lo:x_hi] == 0)
        vn = np.clip((ys - top) / np.maximum(bot - top, 1e-3), 0, 1)
        map_x = np.broadcast_to(np.arange(c0, c1, dtype=np.float32)[None, :], vn.shape).copy()
        if fg_strip is not None:
            # Reuse the field's x coordinates. Replicate the last sample at v=1.
            fr = np.floor(vn * fg_strip.shape[0])
            fg = cv2.remap(fg_strip.view(np.uint8), map_x, fr, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            alpha *= fg == 0
        if not (alpha > 0).any():
            continue
        # synthetic board via strip lookup
        map_y = np.clip(vn * rows - 0.5, 0, rows - 1).astype(np.float32)
        synth = cv2.remap(field, map_x, map_y, cv2.INTER_LINEAR)
        region = out[y_lo:y_hi, x_lo:x_hi]
        # The enclosing tile is small enough to blend contiguous rows.
        # Zero-alpha pixels round-trip through float32 exactly. Avoid three
        # boolean gathers, scatter and a strided channel reduction.
        src = region.astype(np.float32)
        delta = cv2.absdiff(src, synth) if synth.dtype == np.float32 else np.abs(src - synth)
        b, green, red = cv2.split(delta)
        diff = cv2.max(b, cv2.max(green, red))
        alpha = alpha * smoothstep(DIFF_LO, DIFF_HI, diff)
        a = cv2.merge((alpha, alpha, alpha))
        blended = a * synth + (1 - a) * src + .5
        region[:] = np.clip(blended, 0, 255).astype(np.uint8)
        alpha_full[y_lo:y_hi, x_lo:x_hi] = (alpha * 255 + 0.5).astype(np.uint8)
    return out, alpha_full
