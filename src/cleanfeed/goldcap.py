"""Keep the top of a yellow-capped board out of the bench."""

import cv2
import numpy as np


def gold_cap(small, sx, kick, rail):
    """Follow a narrow gold-to-white transition at a consistent panel depth."""
    # The common-depth model only applies to side views. At the end of
    # the rink the wall gets taller as it approaches the camera, and
    # interpolating a distant cap would cut into the visible corner.
    if len(kick) < 0.7 * small.shape[1] or np.ptp(kick) > 0.10 * small.shape[1]:
        return rail
    height = np.median((kick - rail)[::7])
    if not 15 < height < 40:
        return rail
    x = sx.astype(int)
    approx = np.rint(kick - height).astype(int)
    if approx.min() < 10 or approx.max() >= len(small) - 8:
        return rail
    # Quickly reject other venues with no broad yellow cap.
    check = small[approx[::4] + np.arange(-4, 2)[:, None], x[::4]]
    b, g, r = cv2.split(check)
    if cv2.countNonZero(cv2.compare(cv2.subtract(cv2.min(g, r), b), 22, cv2.CMP_GT)) < 0.09 * len(x):
        return rail
    y = approx + np.arange(-8, 8)[:, None]
    strip = small[y, x]
    b, g, r = cv2.split(strip)
    gold = (cv2.subtract(g, b) > 13) & (cv2.subtract(r, b) > 30) & (r > 107) & (g > 80)
    neutral = (cv2.min(g, cv2.min(r, b)) > 135) & (cv2.absdiff(r, b) < 25)
    # Both the cap and a bench uniform can be gold. Only a cap has a
    # bright neutral margin beneath it across all three parts of the rink.
    edge = gold[1:-3] & gold[:-4] & neutral[3:-1] & neutral[4:]
    valid = edge.any(0)
    if valid.mean() < 0.43:
        return rail
    row = len(edge) - edge[::-1].argmax(0)
    depth = kick - y[row, np.arange(len(x))] - 1.15
    typical = np.median(depth[valid])
    good = valid & (np.abs(depth - typical) < 1.7)
    if min(a.mean() for a in np.array_split(good, 3)) < 0.24:
        return rail
    profile = np.interp(x, x[good], depth[good])
    smooth = cv2.GaussianBlur(profile[None], (61, 1), 10.0)[0]
    return np.maximum(rail, kick - smooth)
