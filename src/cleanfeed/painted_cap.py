"""Use the visible underside of a painted cap at steep bends."""
from __future__ import annotations

import cv2
import numpy as np


def follow_cap(small, sx, kick, rail):
    """Recover dark ads lost when the rail detector follows the upper letters.

    A narrow red rail must lead directly into a bright margin, with the
    coloured board below. Require continuity with a measured, unambiguous
    section of the same cap. Keep unsupported columns out of the repair.
    """
    n = len(sx)
    if n < .64 * small.shape[1] or n < 80:
        return rail
    slope = np.abs(kick[22:] - kick[:-22])
    if slope.max() < 5:
        return rail
    height = kick - rail
    if np.median(height[::9]) < 18:
        return rail
    x = np.arange(n)
    # Integer maps let OpenCV gather only a short strip around the
    # existing curve, even when the cap is close to the image edge.
    def strip_at(rows):
        coords = np.empty((*rows.shape, 2), np.int16)
        coords[:, :, 0] = sx
        coords[:, :, 1] = rows
        return cv2.remap(small, coords, None, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REPLICATE)

    y = np.rint(rail).astype(int) + np.arange(-22, 6)[:, None]
    b, g, r = cv2.split(strip_at(y).astype(np.int16))
    red = (r - g > 35) & (r - b > 24) & (b - g > -9) & (g < 111)
    bright = (b > 119) & (g > 119) & (r > 119)
    # The last dark sample under an unclipped painted rail, directly
    # followed by light board. Never fit the underside of a broad red ad.
    edge = (red[3:-3] & (red[2:-4] | red[1:-5]) & bright[5:-1]
            & (bright[4:-2] | bright[6:]) & (g[5:-1] - g[3:-3] > 58))
    if np.count_nonzero(edge) < .23 * n:
        return rail
    edge &= ~red[:-6] | ~red[1:-5] | ~red[2:-4] | ~red[4:-2]
    best = edge.argmax(0)
    detected = edge.any(0)
    cap = y[best + 3, x] + 1.14
    diff = rail - cap
    # Require strong evidence of the same cap on the rest of the board.
    if np.count_nonzero(detected & (abs(diff) < 2.5)) < .20 * n:
        return rail
    valid = detected & (diff > -2.8) & (diff < .70 * height)
    local = cv2.blur(valid.astype(np.float32)[None], (21, 1))[0]
    if not np.any((diff > 2.) & valid & (local > .62)):
        return rail
    line = np.interp(x, x[valid], cap[valid]).astype(np.float32)
    fit = cv2.GaussianBlur(line[None], (13, 1), 2.2)[0]
    used = valid & (abs(cap - fit) < 1.8)
    if np.count_nonzero(used) < 30:
        return rail
    # Require a sustained slope and a sufficiently wide supported run.
    line = np.interp(x, x[used], cap[used]).astype(np.float32)
    line = cv2.GaussianBlur(line[None], (13, 1), 2.)[0]
    lo, hi = np.maximum(0, x - 11), np.minimum(n - 1, x + 11)
    tilt = np.abs(line[hi] - line[lo]) / (hi - lo)
    consistent = cv2.blur(used.astype(np.float32)[None], (19, 1))[0]
    # The cap is unambiguous where a contrasting dark panel begins just
    # below a strip of white board. Do not adjust activity elsewhere.
    offsets = np.arange(2, 10)[:, None]
    yy = np.rint(line).astype(int) + offsets
    dark = cv2.inRange(strip_at(yy), (0, 0, 0), (129, 129, 129)) != 0
    covered = (dark & (yy <= rail + 1)).sum(0)
    seed = used & (tilt > .18) & (consistent > .53) & (covered >= 1)
    sites = cv2.blur(seed.astype(np.float32)[None], (19, 1))[0] > .22
    if not sites.any():
        return rail
    near = cv2.dilate(sites[None].astype(np.uint8), np.ones((1, 37), np.uint8))[0]
    supported = (consistent > .51) & (tilt > .18) & (rail > line) & (near > 0)
    delta = np.where(supported, rail - line, 0.)
    delta = cv2.GaussianBlur(delta[None], (13, 1), 2.)[0]
    return rail - delta

