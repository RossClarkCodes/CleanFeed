"""Lighting of the boards, also underneath the advertisements.

Bare white board between two ads shows its lighting directly. Below an ad it shows
in the print: where the ink has one colour, a gentle change along the board is light.
A letter, the end of a panel or its motion blur changes faster than arena light does.
Those links are left open. The samples and links together give the brightness along
the boards by least squares.
"""
from __future__ import annotations

import cv2
import numpy as np

# Neighbouring pixels of one colour differ by less than this, in grey levels.
STEP = 5.
# Fastest change of the lighting per pixel, relative, its usual size, and uneven ink.
STEEP, USUAL, DRIFT = .006, .003, .0015
# Largest departure from the average along the board, and of a white sample from the others.
RANGE, OUTLIER = .09, .10
# Relative change over seven pixels at which white is the soft edge of a panel.
SOFT, REACH = .035, 3
NODES = 96
_LUMA = np.array([.114, .587, .299], np.float32)
_KERNEL = np.ones((2, 5), np.uint8)


def _white(strip, lum, log, free):
    """Samples of bare board: neutral, bright and calm."""
    hsv = cv2.cvtColor(cv2.convertScaleAbs(strip), cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 32) & (hsv[..., 2] > 133) & free).view(np.uint8)
    # Faded edges around lettering often pass a white/grey colour test.
    white = cv2.erode(white, _KERNEL)
    white[cv2.morphologyEx(cv2.convertScaleAbs(lum), cv2.MORPH_GRADIENT, _KERNEL) > 15] = 0
    wide = np.pad(cv2.blur(log, (3, 3)), ((0, 0), (REACH, REACH)), mode="edge")
    white[np.abs(wide[:, 2 * REACH:] - wide[:, :-2 * REACH]) > SOFT] = 0
    return white


def _links(strip, lum, log, free, core, step, count):
    """Change of the logarithm between neighbouring nodes, and how certain it is."""
    b, green, red = cv2.split(cv2.absdiff(strip[:, 1:], strip[:, :-1]))
    same = (cv2.max(b, cv2.max(green, red)) < STEP) & free[:, 1:] & free[:, :-1] & (lum[:, 1:] > 45)
    same = cv2.erode(same.view(np.uint8), np.ones((1, 3), np.uint8))[core]
    # Noise of about a grey level weighs more in dark ink.
    weight = same * lum[core, 1:] ** 2
    total = weight.sum(0)
    slope = (weight * (log[core, 1:] - log[core, :-1])).sum(0) / np.maximum(total, 1)
    first = step // 2
    at, part = np.arange(0, (count - 1) * step, step), np.s_[first:first + (count - 1) * step]
    slope = np.add.reduceat(slope[part], at)
    # Within a run of pixels the noise of one step cancels in the next.
    spread = 1.5 / np.maximum(np.minimum.reduceat(total[part], at), 1)
    steep = (np.abs(slope) > STEEP * step) & (spread < 1)
    steep = cv2.dilate(steep.astype(np.uint8)[None], np.ones((1, 3), np.uint8))[0] > 0
    spread = np.where(steep, 1e3, spread + DRIFT ** 2 * step)
    # Without evidence the lighting stays about the same.
    certain = 1 / (USUAL * step) ** 2 + 1 / spread
    return slope / spread / certain, certain


def board_light(strip: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray | None:
    """Colour of the clean board, (rows, width, 3) float32, or None without enough bare board.

    ``keep``: (k * rows, width) bool, pixels of players and other objects.
    """
    rows, width = strip.shape[:2]
    strip = strip.astype(np.float32, copy=False)
    free = np.ones((rows, width), bool)
    if keep is not None:
        wide = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8))
        free = wide.reshape(rows, -1, width).max(1) == 0
    core = slice(max(1, rows // 8), rows - max(1, rows // 8))
    lum = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    log = np.log(np.maximum(lum, 8))
    white = _white(strip, lum, log, free)
    if white[core].any():
        white[np.abs(log - np.median(log[core][white[core] > 0])) > OUTLIER] = 0
    # A coloured panel with white text may offer almost no real surface.
    if white[core].mean() < .04:
        return None
    colour = np.array(cv2.mean(strip[core], mask=white[core])[:3], np.float32)
    level = log - np.log(colour @ _LUMA)

    step = max(4, width // NODES)
    count = width // step
    if count < 2:
        return np.broadcast_to(colour, strip.shape).copy()
    change, certain = _links(strip, lum, log, free, core, step, count)
    index, left = np.arange(count), np.arange(count - 1)
    blocks = white[core, :count * step].reshape(-1, count, step)
    number = blocks.sum((0, 2))
    sample = np.where(number > 2, 1 / (.006 ** 2 + .02 ** 2 / np.maximum(number, 1)), 0).astype(np.float64)
    system = np.zeros((count, count))
    system[index, index] = sample + 1
    system[left, left] += certain
    system[left + 1, left + 1] += certain
    system[left, left + 1] -= certain
    system[left + 1, left] -= certain
    counts, shade = white.sum(1), np.zeros(rows, np.float32)
    trust = np.minimum(1, counts / (.08 * width)) / np.maximum(counts, 1)
    for _ in range(2):
        # Lighting along the board, then from the rail down. Each without the other,
        # so unevenly spaced gaps in the print do not bias entire rows.
        rest = (level - shade[:, None])[core, :count * step].reshape(-1, count, step)
        right = sample * (rest * blocks).sum((0, 2)) / np.maximum(number, 1)
        right[:-1] -= certain * change
        right[1:] += certain * change
        node = cv2.solve(system, right[:, None], flags=cv2.DECOMP_CHOLESKY)[1][:, 0]
        along = np.interp(np.arange(width), (index + .5) * step - .5, np.clip(node, -RANGE, RANGE)).astype(np.float32)
        down = np.clip(((level - along) * white).sum(1) * trust, -.05, .05)
        shade = np.convolve(np.pad(down, 1, mode="edge"), [.25, .5, .25], "valid").astype(np.float32)
    return np.exp(along[None] + shade[:, None])[..., None] * colour
