"""Neutral board synthesis.

The clean board is modelled in rectified strip coordinates (v = 0 at the board top, 1 at the kick
plate; one strip column per frame column) as a smooth colour field estimated from the pixels that
already look like plain white board, and from the lighting visible in the ads (see light.py).
This keeps the natural horizontal and vertical shading instead of pasting a flat white graphic.
The field moves with the boards and is smoothed over time.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import BoardGeometry
from .light import board_light

STRIP_ROWS = 16
# Largest change per frame of a surface that has been measured before, in grey levels.
PULSE = .75
DEFAULT_BOARD_BGR = np.array([208.0, 209.0, 210.0], np.float32)


def sample_strip(frame: np.ndarray, g: BoardGeometry, rows: int = STRIP_ROWS) -> np.ndarray:
    """(rows, width, 3) float32 strip sampled between board_top and kick_top."""
    v = (np.arange(rows, dtype=np.float32) + 0.5) / rows
    ys = g.board_top[None, :].astype(np.float32) + v[:, None] * (g.kick_top - g.board_top)[None, :].astype(
        np.float32)
    xs = np.broadcast_to(np.arange(g.x0, g.x1, dtype=np.float32)[None, :], ys.shape)
    return cv2.remap(frame, xs.copy(), ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


class BoardModel:
    def __init__(self, ema: float = 0.06, whip: float = 0.08):
        self.ema = ema
        self.whip = whip                          # pan per frame, in picture widths, that smears all print
        self.reset()

    def reset(self) -> None:
        self.field: np.ndarray | None = None      # (rows, width, 3), aligned to last geometry columns
        self.age: np.ndarray | None = None        # measurements behind each column
        self.x0 = 0

    def update(self, frame, g: BoardGeometry, keep_cols: np.ndarray | None = None,
               shift_x: float = 0.0, strip: np.ndarray | None = None, keep: np.ndarray | None = None) -> np.ndarray:
        """``frame``: BGR numpy array or a frame accessor with sample_strip (cleanfeed.frames).

        ``strip``: optional precomputed (k*STRIP_ROWS, W, 3) strip; it is box-averaged down.
        ``keep_cols``, ``keep``: columns of the frame and pixels of the strip that are not board.
        """
        if strip is not None and strip.shape[0] % STRIP_ROWS == 0:
            strip = cv2.resize(strip, (strip.shape[1], STRIP_ROWS), interpolation=cv2.INTER_AREA)
        elif isinstance(frame, np.ndarray):
            strip = sample_strip(frame, g)
        else:
            strip = frame.sample_strip(g, STRIP_ROWS)
        width = frame.shape[1] if isinstance(frame, np.ndarray) else frame.width
        rows, columns = strip.shape[:2]
        if keep_cols is not None:
            blocked = np.broadcast_to(keep_cols[g.x0:g.x1].astype(bool, copy=False), (rows, columns))
            keep = blocked if keep is None else keep.astype(bool, copy=False) | blocked[:1]
        prev = None if self.field is None else self._align(self.field, self.x0 + shift_x, g.x0, columns)
        light = board_light(strip, keep) if prev is None or abs(shift_x) < self.whip * width else None
        if prev is None:
            self.age = np.full(columns, light is not None, np.float32)
            if light is None:
                gain = np.linspace(1.025, .965, rows, dtype=np.float32)
                light = np.broadcast_to(gain[:, None, None] * DEFAULT_BOARD_BGR, strip.shape).copy()
            self.field, self.x0 = light, g.x0
            return light
        # Newly revealed board has no history. It takes the edge of the known
        # part until its own light has been measured.
        source = np.arange(columns) + g.x0 - self.x0 - shift_x
        seen = (source >= 0) & (source <= self.field.shape[1] - 1)
        self.age = np.where(seen, np.interp(source, np.arange(self.field.shape[1]), self.age), 0).astype(np.float32)
        if light is not None:
            # A change of advertiser can temporarily replace nearly every
            # lighting sample. Limit its effect on the known surface.
            delta = np.maximum(self.ema, 1 / (self.age + 1))[:, None] * (light - prev)
            prev = prev + np.where(self.age[:, None] > 0, np.clip(delta, -PULSE, PULSE), delta)
            self.age = np.minimum(self.age + 1, 60)
        self.field, self.x0 = prev.astype(np.float32, copy=False), g.x0
        return self.field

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
        # A row that is mostly rail belongs to the rail. The first row lying
        # completely on the board gets full opacity when the ramp is one pixel.
        cov = np.clip(2 * cov - 1, 0, 1)
        ramp = np.maximum(1.0, feather_frac * (bot - top))
        edge = np.clip((np.minimum(ys - top, bot - ys) + 0.5) / ramp, 0, 1)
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
