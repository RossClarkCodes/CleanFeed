"""Preserve blurred equipment at a fast-moving silhouette's edge."""
from __future__ import annotations

import cv2
import numpy as np


def protect_pan(mask, score, occ, strip, g, dx, width):
    """Reconnect blurred gloves near a full-size player obstructing the kick plate."""
    speed = abs(dx) / width
    if speed < .009 or not occ.any():
        return mask
    height = float(np.median(g.kick_top - g.board_top))
    if height < .060 * width:
        return mask
    # Start from a substantial body still connected to both the foreground
    # and the obscured kickplate. Isolated lettering must never seed a repair.
    anchor = mask & (score > 3.8)
    base = occ & anchor[-6:].any(0)
    if not base.any():
        return mask
    base = cv2.morphologyEx(base[None].view(np.uint8), cv2.MORPH_OPEN, np.ones((1, max(3, round(.09 * height))), np.uint8))
    if not base.any():
        return mask
    reach = max(3, round(.36 * height))
    body = anchor & (cv2.dilate(base, np.ones((1, 2 * reach + 1), np.uint8)) > 0)
    # The motion blur is horizontal. Let the margin follow displacement,
    # and only recover intermediate-confidence samples along this edge.
    pad = round(min(.36 * height, .98 * abs(dx)))
    fringe = cv2.dilate(body.view(np.uint8), np.ones((9, 2 * pad + 1), np.uint8))
    recover = (fringe > 0) & ~mask & (score > -.45)
    if not recover.any():
        return mask
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    repaired = mask | (recover & (gray < 166))
    filled = cv2.morphologyEx(repaired.view(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 21), np.uint8))
    return repaired | ((fringe > 0) & (filled > 0) & (gray < 180))

