"""Draw a tight line around players on distant boards, using the print behind them.

The foreground network sees one interpolated picture and needs a wide margin.
Here single picture pixels are compared with the print that was seen in the same
place before. A pixel that shows any of the game stays exactly as it is. Only
pixels that are board alone are given to the reconstruction.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CHANNELS = 15
# Log odds that a pixel shows some of the game. Doubt counts for the game.
KEEP = -6.
# A pixel this far from every colour of the known print around it is not that
# print, whatever the network thinks. It was trained on drawn scenes only.
FAR, AROUND = 80, (9, 5)


def exact(access, g, rows=32):
    """The strip again, from single picture pixels instead of interpolated ones.

    Each pixel row of a board less than ``rows`` high has a strip row of its own.
    Interpolation would mix a neighbouring player into it. Returns the strip
    (rows, width, 3), its rows in the picture, and the strip row, fractional, at
    which each pixel lies.
    """
    height = np.maximum(g.kick_top - g.board_top, 1e-3)[None]
    middle = g.board_top[None] + (np.arange(rows)[:, None] + .5) / rows * height
    y = np.rint(middle).astype(int).clip(0, access.height - 1)
    x = np.broadcast_to(np.arange(g.x0, g.x1), y.shape)
    return access.sample_points(y, x), y, ((y - g.board_top[None]) / height * rows - .5).astype(np.float32)


def behind_exact(behind, at):
    """Remembered print at those pixels."""
    x = np.broadcast_to(np.arange(at.shape[1], dtype=np.float32), at.shape).copy()
    return cv2.remap(behind.astype(np.float32), x, at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def inputs(strip, behind, seen, score, mask, height):
    """(1, CHANNELS, rows, width) float32. ``seen`` is the Evidence of the print memory."""
    x = np.zeros((1, CHANNELS, *score.shape), np.float32)
    now = [c.astype(np.float32) for c in cv2.split(strip)]
    for out, c in zip(x[0, :3], now, strict=True):
        np.divide(c, 127.5, out=out)
        out -= 1
    if behind is not None:
        met = (seen.times > 0).astype(np.float32)
        for old_out, gap_out, c, old in zip(x[0, 3:6], x[0, 6:9], now, cv2.split(np.rint(behind)),
                                            strict=True):
            np.divide(old, 127.5, out=old_out)
            old_out -= 1
            old_out *= met
            np.divide(c - old, 40, out=gap_out)
            np.clip(gap_out, -3, 3, out=gap_out)
            gap_out *= met
        x[0, 9] = np.minimum(seen.times, 6) / 6.
        x[0, 10] = seen.known
    x[0, 11] = np.clip(score, -8, 8) / 4
    x[0, 12] = height / 32
    x[0, 13] = mask
    x[0, 14] = seen.smear
    return x


def unexplained(strip, behind, seen):
    """(rows, width) bool: pixels that no known print nearby can account for."""
    around = np.ones(AROUND, np.uint8)
    now = strip.astype(np.float32)
    gap = cv2.max(cv2.subtract(now, cv2.dilate(behind, around)), cv2.subtract(cv2.erode(behind, around), now))
    b, g, r = cv2.split(gap)
    return seen.known & (seen.times >= 2) & (cv2.max(cv2.max(b, g), r) > FAR)


class OutlineNet:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(str(Path(__file__).with_name("outline.onnx")))

    def _odds(self, x):
        width = x.shape[3]
        # Two halvings inside. Repeat the last columns up to a multiple of four.
        self.net.setInput(np.pad(x, ((0, 0), (0, 0), (0, 0), (0, -width % 4)), mode="edge"))
        return self.net.forward()[0, 0, :, :width]

    def __call__(self, access, g, seen, score, mask, height):
        """(rows, width) bool: pixels to keep, and the strip of single pixels they were judged on.

        ``mask`` is the wide outline of the older rules, one of the hints.
        """
        strip, _, at = exact(access, g, len(score))
        behind = behind_exact(seen.behind, at) if seen.behind is not None else None
        keep = self._odds(inputs(strip, behind, seen, score, mask, height)) > KEEP
        if behind is not None:
            keep |= unexplained(strip, behind, seen)
        return keep, strip
