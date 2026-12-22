"""Pale green oval adjoining Boston's reviewed black text reference."""
import cv2
import numpy as np


def add_oval(small, mat, left, top, alpha, limit, on_ice):
    """Extend an established text matte, keeping all native protection active."""
    h, w = alpha.shape
    cx, cy = mat @ (3., 24., 1.)
    u, v = np.ogrid[top:top+h, left:left+w]
    footprint = ((v-cx)/(16*mat[0, 0]))**2 + ((u-cy)/(6*mat[1, 1]))**2 < 1.
    if on_ice is not None:
        footprint &= on_ice
    sample = small[top:top+h, left:left+w]
    b, g, r = cv2.split(sample.astype(np.int16))
    green = g - np.maximum(b, r)
    pale = ((green > 5) & (green < 58) & (g > 168) & (g < 241)
            & (b > 128) & (r > 128) & (np.abs(b-r) < 15))
    core = footprint & pale & (green > 13)
    if core.sum() < 14:
        return
    # Reject green objects continuing beyond the projected print, including
    # bright sleeves. Keep away from players crossing the mark itself.
    near = cv2.dilate(footprint.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if np.count_nonzero(near & ~footprint & (green > 15)) > 10:
        return
    ice = (g > 201) & (np.abs(b-r) < 14) & (np.abs(g-b) < 10)
    exposed = np.count_nonzero(near & ~footprint & ice)
    if exposed <= 18:
        return
    wrong = (g < 165) | (r < 125) | (b < 125) | (np.abs(b-r) > 20) | (green > 58)
    keep = cv2.dilate(wrong.astype(np.uint8), np.ones((3, 3), np.uint8))
    paint = footprint & pale & (keep == 0)
    amount = np.clip((green - 5) * 31, 0, 255).astype(np.uint8)
    amount[~paint] = 0
    strength = min(1., (exposed - 18) / 28., (core.sum() - 13) / 19.)
    cv2.convertScaleAbs(amount, dst=amount, alpha=strength)
    # At source resolution reject dark and saturated pixels before compositing.
    edge = cv2.dilate(amount, np.ones((3, 3), np.uint8)) > 0
    limit[edge] = (116, 151, 116)
    cv2.max(alpha, amount, dst=alpha)
