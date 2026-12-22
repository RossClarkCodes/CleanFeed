"""Trim coloured print caught in a conservative foreground mask at rink bends.

Only the mask changes. A post keeps its own pixels. No synthetic post or
player is drawn, and no temporal mask is painted onto a later frame.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import BoardGeometry


def _posts(gray, chroma, slope):
    """Locate narrow, neutral glass supports from the foot of a sloping board."""
    height, width = gray.shape
    ridge = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 11), np.uint8))
    base = slice(-7, -1)
    foot = ((ridge[base] > 14) & (gray[base] > 65) & (gray[base] < 161) & (chroma[base] < 27))
    cols = np.flatnonzero((foot.sum(0) >= 3) & (np.abs(slope) > .21))
    if not len(cols) or len(cols) > width * .12:
        return None

    # A glass support can end halfway up the strip. Fit its tilt using
    # the better exposed bottom, then keep only the supported length.
    rows = np.arange(height)[:, None, None]
    lean = np.arange(-1, 8)[None, :, None] * np.sign(slope[cols])[None, None, :]
    x = np.clip(cols[None, None, :] + np.rint(lean * (height - 5 - rows) / (height - 1)).astype(int), 0, width - 1)
    contrast = ridge[rows, x].astype(np.float32)
    sat = chroma[rows, x].astype(np.float32)
    light = gray[rows, x].astype(np.float32)
    score = (np.clip((contrast - 8) / 24, 0, 1) * np.clip((36 - sat) / 13, 0, 1)
             * np.clip((light - 43) / 29, 0, 1))
    quality = score.mean(0) + score[base].mean(0) + score[:6].mean(0) * .5
    valid = np.flatnonzero(quality.max(0) > 1.0)
    if not len(valid):
        return None
    best = quality[:, valid].argmax(0)
    keep = cv2.blur((score[:, best, valid] > .15).astype(np.float32), (1, 7)) > .25
    post = np.zeros_like(gray, np.uint8)
    post[np.arange(height)[:, None], x[:, best, valid]] = keep
    return cv2.dilate(post, np.ones((1, 3), np.uint8))


def _panel(pixels, hsv, mask):
    """Recover flat colour continuous with a clearly exposed sponsor panel."""
    _, sat, value = cv2.split(hsv)
    available = (sat > 67) & (value >= 65) & ~mask
    available[:2] = available[-2:] = False
    if np.count_nonzero(available) < 1000:
        return None
    # Smooth the two leading histogram axes, retaining red-channel
    # separation between the panel and warm skin or jersey highlights.
    hist = cv2.calcHist([pixels], [0, 1, 2], available.astype(np.uint8), [12] * 3, [0, 256] * 3)
    hist = cv2.blur(hist, (3, 3))
    peak = np.array(np.unravel_index(hist.argmax(), hist.shape))
    centre = (peak + .5) * (256. / 12.)
    seed = cv2.inRange(pixels, centre - 23, centre + 23)
    seed[~available] = 0
    if cv2.countNonZero(seed) < 1000:
        return None
    colour = np.array(cv2.mean(pixels, seed)[:3])
    # Exclude low-contrast pucks over dark ads and washed-out, blurred
    # jerseys on bright backgrounds. Never borrow colours across a gap.
    if not 42 < colour.mean() < 131:
        return None
    match = cv2.inRange(pixels, colour - 15, colour + 15)
    flat = cv2.erode(match, np.ones((3, 5), np.uint8))
    exposed = flat.copy()
    exposed[mask] = 0
    nearby = cv2.dilate(exposed, np.ones((31, 45), np.uint8))
    return (flat & nearby) > 0


def refine(strip: np.ndarray, mask: np.ndarray, g: BoardGeometry, occ: np.ndarray) -> np.ndarray:
    """Trim mask spill near posts and on flat panels in resolved corners.

    Inputs are the rectified BGR strip, a boolean foreground mask, full-res
    geometry and kick-plate occlusion indexed relative to the strip.
    """
    if strip.shape[0] < 16 or strip.shape[1] < 48:
        return mask
    x = np.arange(strip.shape[1])
    lo, hi = np.maximum(x - 16, 0), np.minimum(x + 16, len(x) - 1)
    slope = (g.kick_top[hi] - g.kick_top[lo]) / (hi - lo)
    bend = (np.abs(slope) > .14) & (g.kick_top - g.board_top >= 30)
    if not np.any(bend & mask.any(0)):
        return mask

    pixels = strip.astype(np.uint8)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    b, green, r = cv2.split(pixels)
    chroma = cv2.max(b, cv2.max(green, r)) - cv2.min(b, cv2.min(green, r))
    posts = _posts(gray, chroma, slope)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    solid = _panel(pixels, hsv, mask)
    if posts is None and solid is None:
        return mask
    # Protect the full-width base of a player, including motion blur. Keep
    # neighbouring neutral dark strokes even if they cross a matching hue.
    body = cv2.morphologyEx(occ[None].astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
    body = cv2.dilate(body, np.ones((1, 19), np.uint8)) > 0
    core = ((gray < 47) & (chroma < 16)) | (gray < 21)
    protected = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    protected |= body

    remove = np.zeros_like(mask) if solid is None else solid & (chroma > 26)
    if posts is not None:
        # Only trim text if the same hue has ample independent support
        # elsewhere on the board. Hue wraps around at red in OpenCV.
        ink = (gray < 156) & (chroma > 16) & ~mask
        ink[:2] = ink[-2:] = False
        hue = hsv[:, :, 0]
        counts = np.bincount(hue[ink], minlength=180)
        support = np.convolve(np.pad(counts, 7, mode="wrap"), np.ones(15), "valid") > 180
        letters = (chroma > 11) & support[hue] & (gray < 154) & (gray > 26)
        near = cv2.dilate(posts.max(0, keepdims=True), np.ones((1, 69), np.uint8))
        printed = cv2.dilate(letters.astype(np.uint8), np.ones((3, 5), np.uint8))
        remove |= (printed & near) > 0
        # A gray post can be brighter than the letters behind it. It then
        # loses its dark-ridge response, but remains a neutral stroke.
        protected |= (gray < 166) & (chroma < 10)
        protected |= (posts > 0) & (gray < 166) & (chroma < 32)
        # Do not drop and re-acquire a post when its silhouette runs across
        # a bright letter. Restore just the supported neutral centre.
        mask = mask | ((posts > 0) & (chroma < 20) & (gray < 166) & bend[None])
    return mask & ~(remove & bend[None, :] & ~protected)
