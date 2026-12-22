"""Discard a false vertical connection from the net to isolated printed type."""

import cv2
import numpy as np


def clear_goal_text(strip, mask, score, protected):
    """Require a repeated line of isolated strokes between clear paper margins."""
    if strip.shape[0] != 32 or strip.shape[1] < 700 or not mask.any():
        return mask
    image = strip.astype(np.uint8, copy=False)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    paper = gray > 142
    margin = paper[5:8].all(0) & paper[26:29].all(0)
    if not (mask[9:25].any(0) & margin).any():
        return mask
    bits = cv2.compare(gray, 109, cv2.CMP_LT)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bits)
    _, y, w, h, area = stats.T
    glyph = (y >= 7) & (y <= 14) & (y + h <= 26) & (w >= 5) & (w <= 35) & (h >= 9) & (h <= 15) & (area >= 38) & (area <= 215)
    if glyph.sum() < 5:
        return mask
    # Reject dark strokes not separated from equipment on both sides.
    b, g, r = cv2.split(image)
    chroma = cv2.subtract(cv2.max(b, cv2.max(g, r)), cv2.min(b, cv2.min(g, r)))
    bad = (chroma > 36) | (score > 3.3) | ~margin[None]
    glyph[labels[bad & (bits != 0)]] = False
    good = glyph[labels]
    if glyph.sum() < 5 or not (good & mask).any():
        return mask
    # Require a group of comparable characters with already visible gaps.
    x = stats[:, 0] + w // 2
    centers = np.zeros((1, strip.shape[1]), np.uint8)
    centers[0, x[glyph]] = 1
    group = cv2.boxFilter(centers, -1, (151, 1), normalize=False, borderType=cv2.BORDER_CONSTANT)
    glyph &= group[0, x] >= 5
    selected = glyph[labels]
    if not (selected & mask).any():
        return mask
    clear = cv2.dilate(selected.view(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # A darker object, a separate mark or a shaft must not be recruited
    # with the print, even when it is one pixel outside the letter.
    foreign = (bits != 0) & ~good
    safe = cv2.dilate(foreign.view(np.uint8), np.ones((3, 5), np.uint8)) == 0
    return mask & ~(clear & safe & ~bad & ~protected)
