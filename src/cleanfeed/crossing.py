"""Keep equipment and uniforms intact where they cross board lettering."""
from __future__ import annotations

import cv2
import numpy as np

from .guard import _component_mask


def _restore_edges(mask, score, strip, labels, linked):
    """Repair gaps cut into a player by post and lettering suppression.

    A helmet, sleeve or taped shaft can extend past the columns where the
    player blocks the kickplate. Require both dark and light equipment in
    the *retained* part of that same silhouette. Large dark printed shapes
    can themselves have high scores and touch the kickplate.
    """
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    core = mask & (score > 4.5)
    light = gray >= 140
    bright_count = np.bincount(labels[core & light], minlength=len(linked))
    dark_count = np.bincount(labels[core & (gray <= 72)], minlength=len(linked))
    players = (linked != 0) & (bright_count >= 4) & (dark_count >= 8)
    if not players.any():
        return mask

    # Grow only a short distance from a strong missing prediction. Require
    # a retained light edge nearby too, so this cannot fill an entire logo.
    player = _component_mask(players, labels)
    missing = player & ~mask & (score > 4)
    edge = player & mask & light & (score > 2.5)
    repair = cv2.dilate(missing.view(np.uint8), np.ones((11, 13), np.uint8))
    nearby = cv2.dilate(edge.view(np.uint8), np.ones((9, 17), np.uint8))
    return mask | (player & ((repair & nearby) != 0))


def _protect_blurred(mask, score, linked, dark, strip):
    """Keep a slanted, motion-blurred shaft even when its light ridge disappears."""
    missing = linked & ~mask
    # A qualifying shaft reaches at least 30 out of 32 rows.
    if not missing[:3].any() or not missing[-3:].any() or cv2.countNonZero(missing) < 64:
        return mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(missing)
    candidates = np.flatnonzero(
        (stats[:, 3] >= score.shape[0] - 2)
        & (stats[:, 2] >= 10) & (stats[:, 2] <= 36)
        & (stats[:, 4] >= 64) & (stats[:, 4] <= 320)
    )
    for k in candidates:
        if k == 0:
            continue
        rows, cols = np.where(labels == k)
        offset = cols[rows < 5].mean() - cols[rows >= score.shape[0] - 5].mean()
        if abs(offset) < 7 or np.count_nonzero(score[rows, cols] > 5.5) < 20:
            continue
        pixels = strip[rows, cols]
        muted = (pixels.min(axis=1) > 110) & (pixels.max(axis=1) < 220)
        if muted.mean() < .45 or dark[rows, cols].mean() < .5:
            continue
        span = cv2.dilate((labels == k).astype(np.uint8), np.ones((3, 5), np.uint8))
        mask = mask | ((span > 0) & (score > -1))
    return mask


def protect_crossings(mask, score, occ, strip):
    """Restore only current-frame foreground decisions linked to the kickplate.

    A diagonal shaft can be several columns from its contact with the yellow
    strip. Local lettering and history tests may otherwise cut holes through
    the shaft. Restore small gaps in an established silhouette first. For
    isolated tape require a narrow light ridge over several rows of print.
    """
    if not occ.any() or not np.any((score > -1) & ~mask):
        return mask
    high = (score > 1.25).astype(np.uint8)
    if not np.any(high[-5:, occ]):
        return mask
    n, labels = cv2.connectedComponents(high)
    linked = np.zeros(n, np.uint8)
    linked[labels[-5:, occ]] = 1
    linked[0] = 0
    original = mask
    if np.any((score > 4) & ~mask):
        mask = _restore_edges(mask, score, strip, labels, linked)
    hsv = cv2.cvtColor(strip.astype(np.uint8, copy=False), cv2.COLOR_BGR2HSV)
    colour = cv2.inRange(hsv, (0, 90, 50), (179, 255, 210))
    if cv2.countNonZero(colour) < 36:
        return mask
    dark = cv2.boxFilter((colour > 0).astype(np.uint8), cv2.CV_16U, (13, 9), normalize=False) > 35
    if not np.any(dark & high):
        return mask
    bright = cv2.inRange(strip, (160, 160, 160), (225, 225, 225))
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    tape = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, 9), np.uint8)) > 18
    points = high & bright & tape & dark
    supported = _component_mask(linked, labels)
    # Edge repairs must not split a shaft into two unsupported fragments.
    mask = mask | _protect_blurred(original, score, supported, dark, strip)
    points &= supported
    if cv2.countNonZero(points) < 7:
        return mask
    dense = cv2.boxFilter(points, cv2.CV_16U, (11, 13), normalize=False)
    spread = cv2.dilate(points, np.ones((1, 11), np.uint8))
    rows = cv2.boxFilter(spread, cv2.CV_16U, (1, 13), normalize=False, borderType=cv2.BORDER_CONSTANT)
    seeds = (rows >= 5) & (dense >= 7) & (points > 0)
    if not seeds.any():
        return mask
    span = cv2.dilate(seeds.astype(np.uint8), np.ones((11, 11), np.uint8))
    return mask | ((span > 0) & (score > -1))


def white_helmets(strip, score, occ, height):
    """Recover a pale helmet over lettering when its foreground score drops."""
    if not occ.any():
        return None
    strip = strip.astype(np.uint8, copy=False)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    bc, gc, rc = cv2.split(strip)
    sat = cv2.max(bc, cv2.max(rc, gc)) - cv2.min(bc, cv2.min(rc, gc))
    bright = ((gray > 196) & (sat < 35)).view(np.uint8)
    near = cv2.dilate(occ[None].view(np.uint8), np.ones((1, 19), np.uint8))
    anchor = (score > 4.5) & (gray < 86) & (near > 0)
    if not anchor.any():
        return None
    # Search upward from a dark uniform that crosses the yellow strip.
    # The horizontal margin allows for a skater leaning into the play.
    bright &= cv2.dilate(anchor.view(np.uint8), np.ones((25, 53), np.uint8), anchor=(26, 0))
    _, _, stats, centres = cv2.connectedComponentsWithStats(bright)
    w, h, area = stats[1:, 2:].T
    options = np.flatnonzero((w >= 4) & (h >= 2) & (h <= 9) & (area >= 9) & (area >= w * h * .32))
    if not len(options):
        return None
    rows, cols = gray.shape
    result = None
    for k in options + 1:
        x, y = np.rint(centres[k]).astype(int)
        size = height[x]
        if not .085 * size <= stats[k, 2] <= .33 * size or y >= rows-4:
            continue
        radius = max(3, round(.145 * size))
        a, b = max(0, x-3*radius), min(cols, x+3*radius+1)
        yy, xx = np.where(anchor[y+3:, a:b])
        if len(yy) < 6:
            continue
        # A light dome with a darker face immediately below. Require a
        # warm patch to avoid recovering white letters on blue panels.
        c, d = max(x - radius, 0), min(x + radius + 1, cols)
        face = strip[y+3:y+10, c:d].astype(np.int16)
        blue, green, red = cv2.split(face)
        warm = np.count_nonzero((red > blue + 7) & (red < blue + 53) & (red > green + 3)
                                & (green > blue - 16) & (red < 185) & (blue > 67))
        # With a clear highlight a visor can leave very little skin visible.
        if warm < (5 if gray[y, x] >= 218 else 7):
            continue
        if gray[y, x] < 183 or gray[y+3:y+10, c:d].min() > 154:
            continue
        peak = int(gray[max(0, y-2):y+3, c:d].max())
        surroundings = gray[max(0, y-2):y+3, a:b]
        if peak < 205 or np.mean(surroundings >= peak - 14) > .37:
            continue
        support = np.mean(score[y+3:y+10, c:d] > -4)
        if np.mean(sat[y+3:y+10, c:d]) > 39 or support < (.44 if warm >= 20 else .52):
            continue
        # Connect the face only as far as the nearest supported shoulder.
        yy, xx = yy + y + 3, xx + a
        nearest = np.argsort((yy-y)**2 + (xx-x)**2)[:16]
        shoulder = round(xx[nearest].mean()), round(yy[nearest].mean())
        if shoulder[1] - y < 8:
            continue
        if result is None:
            result = np.zeros_like(gray)
        cv2.ellipse(result, (int(x), int(y)+3), (radius, 7), 0, 0, 360, 1, -1)
        cv2.line(result, (int(x), int(y)+5), shoulder, 1, 2 * radius)
    if result is None:
        return None
    neutral = (cv2.subtract(bc, rc) < 27) & (gray > 90) & (sat < 76)
    return result.view(bool) & (neutral | (score > 0))
