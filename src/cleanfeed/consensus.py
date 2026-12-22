"""Use previously exposed lettering to remove flashes beside moving skaters."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class _Columns:
    """Nearest-neighbour lookup with one horizontal shift per run of columns.

    A registered board maps every scan line identically. Copy contiguous runs
    directly. If zoom or parallax fragments the map, use OpenCV's dense grid.
    """

    def __init__(self, coords, rows, source_width):
        self.width = len(coords)
        self.coords = coords
        self.source_width = source_width
        self.grid = None
        x = coords.astype(np.int16, copy=False)
        breaks = np.flatnonzero(np.diff(x.astype(np.int32)) != 1) + 1
        if len(breaks) > 24:
            self.grid = np.empty((rows, self.width, 2), np.int16)
            self.grid[..., 0] = x
            self.grid[..., 1] = np.arange(rows)[:, None]
            return
        self.runs = []
        left = 0
        self.pad = False
        for right in [*breaks.tolist(), self.width]:
            offset = int(x[left]) - left
            a, b = max(left, -offset), min(right, source_width - offset)
            if a != left or b != right:
                self.pad = True
            if a < b:
                self.runs.append((slice(a, b), slice(a + offset, b + offset)))
            left = right

    def sample(self, data, border=0):
        # Evidence may be older than the last raw image when an intervening
        # frame had no candidates. Respect its actual width after a pan.
        if data.shape[1] != self.source_width:
            return _Columns(self.coords, len(data), data.shape[1]).sample(data, border)
        if self.grid is not None:
            return cv2.remap(data, self.grid, None, cv2.INTER_NEAREST, borderValue=(border,) * 3)
        if len(self.runs) == 1 and not self.pad:
            return data[:, self.runs[0][1]]
        out = np.empty((len(data), self.width, *data.shape[2:]), dtype=data.dtype)
        if self.pad:
            out.fill(border)
        for dest, source in self.runs:
            out[:, dest] = data[:, source]
        return out


def _blocks(gray):
    """The same windows are used against both reference frames."""
    result = []
    for left in range(0, gray.shape[1] - 63, 96):
        block = gray[2:-2:3, left:left + 96]
        if cv2.meanStdDev(block)[1].item() >= 9:
            result.append((left, left + block.shape[1], block))
    return result


def _correspondence(gray, past, offset, blocks):
    """Register the board face locally. Ignore flat and occluded windows."""
    width = gray.shape[1]
    radius = min(74, 18 + round(abs(offset) * .20))
    rows = slice(2, -2, 3)
    centers, shifts = [], []
    # Fit local displacements because of perspective, zoom and the curved ends.
    for left, right, block in blocks:
        a = max(0, left + offset - radius)
        b = min(past.shape[1], right + offset + radius)
        if b - a < right - left:
            continue
        corr = cv2.matchTemplate(past[rows, a:b], block, cv2.TM_CCOEFF_NORMED)
        _, quality, _, loc = cv2.minMaxLoc(corr)
        if quality >= .57:
            centers.append((left + right) // 2)
            shifts.append(a + loc[0] - left)
    if len(centers) < 2:
        return None
    x = np.arange(width)
    return x + np.interp(x, centers, shifts).round().astype(int)


def _bounds(old, exposed, bounds):
    if not bounds:
        shape = np.ones((3, 5), np.uint8)
        bounds.append(cv2.dilate(cv2.copyTo(old, exposed), shape))
        bounds.append(cv2.bitwise_not(cv2.dilate(cv2.bitwise_not(old, mask=exposed), shape)))
    return bounds


def _vote(image, gray, ref, origin, blocks):
    old, luma, exposed, old_origin, clear, bounds = ref
    coords = _correspondence(gray, luma, round(origin - old_origin), blocks)
    if coords is None:
        return (np.zeros_like(gray, bool),) * 2
    # Only use unprotected samples from the original feed. No unbounded
    # propagation or feedback from a prior reconstruction.
    # A reference is used at two ages. Build its colour envelope only
    # on first use, before registration, while its source is unchanged.
    _bounds(old, exposed, bounds)
    columns = _Columns(coords, len(gray), old.shape[1])
    high = columns.sample(bounds[0])
    low = columns.sample(bounds[1], 255)
    diff = cv2.max(cv2.subtract(image, high), cv2.subtract(low, image))
    matches = cv2.inRange(diff, (0, 0, 0), (14, 14, 14))
    # A colour match by itself is insufficient. A black jersey can easily
    # match a black letter. Check neighbourhood structure at two scales.
    earlier = columns.sample(luma)
    stable = cv2.compare(cv2.absdiff(gray, earlier), 30, cv2.CMP_LT)
    support = cv2.blur(stable, (17, 9)) > 130
    local = cv2.blur(matches, (7, 5)) > 150
    definite = (matches != 0) & support & local
    same = cv2.inRange(cv2.absdiff(image, columns.sample(old)),
                       (0, 0, 0), (25, 25, 25))
    idx = coords.astype(np.int16).clip(0, len(clear) - 1)
    fixed = (same != 0) & (cv2.blur(same, (11, 7)) > 142) & clear[idx][None, :]
    return definite, fixed


class InkConsensus:
    """Two independent observations of visible print, with no added delay."""

    def __init__(self):
        self.frames = deque(maxlen=19)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.travel = 0.
        self.evidence = None

    def update(self, image, gray, mask, x0, dx, occ, score, moving=None, grid=None, matched=None):
        width = mask.shape[1]
        if width < 400 or abs(dx) >= .055 * width:
            self.reset()
            return mask
        self.travel += dx
        origin = x0 - self.travel
        previous = self.frames
        clear = cv2.dilate(occ[None].astype(np.uint8), np.ones((1, 9), np.uint8))[0] == 0
        current = image, gray, (~mask).view(np.uint8), origin, clear, []
        if len(previous) < 6 or not mask.any():
            previous.append(current)
            return mask
        blocks = _blocks(gray)
        near, a = _vote(image, gray, previous[-6], origin, blocks)
        far, b = _vote(image, gray, previous[0], origin, blocks) if len(previous) >= 12 else (False, False)
        previous.append(current)
        # Small isolated objects, untextured areas and white tape are excluded.
        ink = cv2.compare(gray, 156, cv2.CMP_LT)
        dense = cv2.blur(ink, (21, 15)) > 34
        safe = (gray > 25) & (gray < 174) & dense
        if moving is not None:
            safe &= moving == 0
        # A faint horizontal dip can be the puck crossing dark print.
        dip = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 1), np.uint8))
        flat = cv2.absdiff(cv2.blur(gray, (5, 1)), gray) < 4
        line = ((gray < 74) & (dip > 4) & (dip < 40) & flat).view(np.uint8)
        streak = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
        safe &= cv2.dilate(streak, np.ones((3, 3), np.uint8)) == 0
        sparse = (near | far) & (((score < 3.) & clear) | (score < -2.5))
        repeat = (near & far) & (score < 5.3) & (clear | (score < -.5))
        # A narrow part of the lettering can be persistently marked as
        # foreground. Require matching structure and exposed rail in all
        # three observations, with pale material beside the stroke.
        paper = cv2.dilate(gray, np.ones((13, 15), np.uint8)) > 160
        still = a & b & clear & paper & (score < 1.)
        candidate = safe & (sparse | repeat | still)
        support = cv2.blur((candidate | ~mask).view(np.uint8) * 255, (7, 5))
        # Hysteresis on the decision only. An unmatched dark object or
        # change of colour invalidates local evidence immediately.
        level = candidate.astype(np.uint8) * 3
        if self.evidence is not None and grid is not None:
            prev = (grid.sample(self.evidence) if isinstance(grid, _Columns)
                    else cv2.remap(self.evidence, grid, None, cv2.INTER_NEAREST))
            recent = cv2.dilate(prev, np.ones((3, 3), np.uint8))
            hold = safe & (score < 3.) & (clear | (score < -1.)) & matched
            cv2.add(level, recent, dst=level, mask=hold.view(np.uint8))
        self.evidence = cv2.subtract(cv2.min(level, 7), 1)
        return mask & ~((level > 3) | ((level > 0) & (support > 174)))
