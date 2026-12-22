"""Reject isolated changes of the lettering mask in file exports."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .consensus import _Columns


@dataclass
class Observation:
    pixels: np.ndarray
    gray: np.ndarray
    keep: np.ndarray
    coords: np.ndarray | None
    score: np.ndarray
    blocked: np.ndarray
    moving: np.ndarray | None
    protected: np.ndarray


def _compare(here, other, columns, area, gray):
    """Require adjacent original pixels with the same colour and texture."""
    prior = columns.sample(other.pixels)[area]
    same = cv2.inRange(cv2.absdiff(here.pixels[area], prior), (0, 0, 0), (28, 28, 28))
    matches = (same != 0) & (cv2.blur(same, (9, 5)) > 130)
    # A puck on a dark panel can be only a few levels darker than print.
    low = cv2.erode(cv2.cvtColor(prior, cv2.COLOR_BGR2GRAY), np.ones((3, 3), np.uint8))
    depth = cv2.subtract(low, gray)
    new_dark = (gray < 90) & (depth > 4)
    return matches, new_dark, depth


def resolve(before, here, after):
    """Only change the central decision. Never mix frames or propagate edits."""
    if here is None or before is None or after is None or here.coords is None or after.coords is None:
        return None
    # Reverse the next-to-current map. A folded, unreliable map cannot
    # provide evidence of what lies on the other side of a moving player.
    coords = after.coords
    if (np.diff(coords) < 0).any():
        return None
    right = np.interp(np.arange(here.keep.shape[1]), coords, np.arange(len(coords)),
                      left=-1, right=-1).round().astype(int)
    left = here.coords
    rows = len(here.keep)
    earlier = _Columns(left, rows, before.keep.shape[1])
    later = _Columns(right, rows, after.keep.shape[1])
    first = earlier.sample(before.keep.view(np.uint8)).view(bool)
    last = later.sample(after.keep.view(np.uint8)).view(bool)
    # Only a central disagreement with both neighbours can change the
    # decision. Keep the full radius of every filter around that box.
    valid = (left >= 0) & (left < before.keep.shape[1]) & (right >= 0) & (right < after.keep.shape[1])
    change = (here.keep != first) & (here.keep != last) & (here.gray < 180) & valid
    x, y, w, h = cv2.boundingRect(change.view(np.uint8))
    result = here.keep.copy()
    if not w:
        return result
    # The widest filter is the 23 x 15 ink density estimate.
    region = slice(max(0, x - 11), x + w + 11)
    area = (slice(max(0, y - 7), y + h + 7), region)
    gray = here.gray[area]
    good_a, dark_a, depth_a = _compare(here, before, earlier, area, gray)
    good_b, dark_b, depth_b = _compare(here, after, later, area, gray)
    common = good_a & good_b & change[area]
    # A hole in a consistent silhouette is filled from the current feed.
    # Isolated specks of print have the opposite polarity.
    restore = common & ~here.keep[area]
    ink = cv2.blur(cv2.compare(gray, 154, cv2.CMP_LT), (23, 15)) > 36
    weaken = common & here.keep[area] & ink & (gray > 35) & ~here.protected[area]
    weaken &= ~(dark_a | dark_b)
    score = here.score[area]
    weaken &= (score < -1.) | ((score < 2.) & ~here.blocked[region])
    if here.moving is not None:
        weaken &= here.moving[area] == 0
    # A false motion signal can briefly unmask a piece of exposed print.
    # Require clear rail and visible surface on both sides. Veto thin
    # equipment even on an otherwise matching dark stroke.
    if here.moving is not None and np.any(here.moving[area]):
        exposed = cv2.blur((~first[area] & ~last[area]).view(np.uint8) * 255, (7, 5)) > 205
        paper = cv2.dilate(gray, np.ones((11, 15), np.uint8)) > 154
        print_near = cv2.blur(cv2.compare(gray, 151, cv2.CMP_LT), (23, 13)) > 14
        clear = cv2.dilate(here.blocked[None, region].view(np.uint8), np.ones((1, 11), np.uint8)) == 0
        safe = common & exposed & paper & print_near & clear & ~here.protected[area]
        safe &= (score < -1.) & (gray > 78) & (depth_a < 4) & (depth_b < 4)
        weaken |= safe & (here.moving[area] > 0)
    result[area] = (here.keep[area] & ~weaken) | restore
    return result
