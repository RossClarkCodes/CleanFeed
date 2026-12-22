"""Reject a colour-and-shape combination that otherwise flashes behind the net."""
from __future__ import annotations

import cv2
import numpy as np


def clear_badge(mask, strip, g, protected, width):
    """Clear isolated red inverted triangles crowned with green on light boards.

    Require a continuous taper, uninterrupted light margins, and both ink colours.
    Never expand across a shadow, other colour, protected crossing or jersey.
    """
    if width < 960 or not mask.any():
        return mask
    height = g.kick_top - g.board_top
    if height.max() < .058 * width:
        return mask
    image = strip.astype(np.uint8, copy=False)
    b, green, r = cv2.split(image)
    leaf = cv2.subtract(green, cv2.max(b, r))
    if leaf[4:13].max() < 20:
        return mask
    red = cv2.subtract(r, cv2.max(b, green))
    ink = cv2.compare(red, 60, cv2.CMP_GT) & cv2.compare(r, 88, cv2.CMP_GE)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    ids = np.flatnonzero((stats[:, 3] >= 16) & (stats[:, 3] <= 23) & (stats[:, 2] >= 34) & (stats[:, 4] >= 280))
    result = mask
    for k in ids:
        x, y, w, h, area = stats[k]
        if not k or y < 4 or y > 8 or x < 4 or x + w + 4 >= mask.shape[1] or not .43 < area / (w * h) < .65:
            continue
        region = np.s_[y-2:y+h+2, x-4:x+w+4]
        if not mask[region].any() or not .38 * height[x+w//2] < w < .78 * height[x+w//2]:
            continue
        logo = labels[y:y+h, x:x+w] == k
        rows = logo.sum(1)
        if (rows[2:6].mean() < .60*w or rows[-4:].mean() > .37*w
                or np.count_nonzero(np.diff(rows[5:]) > 2) > 1):
            continue
        crown = leaf[y-1:y+6, x+w//4:x+3*w//4]
        if np.count_nonzero(crown > 14) < .055*w:
            continue
        # Use only observed print. A dark or neutral object in front of it
        # must keep its own pixels even if it crosses the recognised badge.
        sample = image[region]
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        if np.count_nonzero((gray < 95) & (np.ptp(sample, axis=2) < 20)) > 3:
            continue
        if np.mean(gray[-2:] > 139) < .83 or min(np.mean(gray[:, :3] > 132), np.mean(gray[:, -3:] > 132)) < .85:
            continue
        strong = (red[region] > 22) | (leaf[region] > 9)
        ink_zone = cv2.dilate((labels[region] == k).view(np.uint8), np.ones((5, 9), np.uint8))
        eligible = strong & (ink_zone > 0) & (gray > 36) & (np.ptp(sample, axis=2) >= 20)
        if protected is not None:
            eligible &= ~protected[region]
        if result is mask:
            result = mask.copy()
        result[region] &= ~eligible
    return result

