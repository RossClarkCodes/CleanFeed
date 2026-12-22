"""Check for strokes exposed above moving skaters in earlier source frames."""
from collections import deque

import cv2
import numpy as np

from .consensus import _blocks, _correspondence


def _evidence(gray, ref, origin, top, kick, blocks, columns=None, sample=None):
    luma, exposed, previous, old_top, old_kick = ref
    coords = _correspondence(gray, luma, round(origin - previous), blocks)
    if sample is None:
        sample = gray
    if coords is None:
        return (np.zeros_like(sample, bool),) * 2
    # A skater can pull the fitted rails toward the ice or the crowd.
    # Subtract global camera displacement from the local fit deviation.
    x = coords.clip(0, len(old_top) - 1)
    ot = old_top[x]
    oh = (old_kick[x] - ot).clip(12, None)
    h = kick - top
    dy = top + .5 * h - ot - .5 * oh
    shift = np.median(dy)
    if columns is not None:
        coords, top, ot, oh, h = coords[columns], top[columns], ot[columns], oh[columns], h[columns]
    gray = sample
    grid = np.empty((*gray.shape, 2), np.int16)
    grid[..., 0] = coords
    v = (np.arange(len(gray), dtype=np.float32)[:, None] + .5) / len(gray)
    grid[..., 1] = np.rint(((top - ot - shift) + v * h) * len(gray) / oh - .5)
    prior = cv2.remap(luma, grid, None, cv2.INTER_NEAREST, borderValue=255)
    valid = cv2.remap(exposed, grid, None, cv2.INTER_NEAREST)
    # Require agreement over a patch, including light areas between letters.
    diff = cv2.absdiff(gray, prior)
    same = cv2.compare(diff, 33, cv2.CMP_LT)
    coverage = cv2.blur(same & valid, (11, 7))
    shape = np.ones((3, 5), np.uint8)
    dark = cv2.erode(prior | cv2.bitwise_not(valid), shape)
    bright = cv2.dilate(prior & valid, shape)
    matches = (cv2.subtract(dark, gray) < 5) & (cv2.subtract(gray, bright) < 18)
    matched = matches & (coverage > 110) & (dark < 93)
    tight = (diff <= 24) & (valid > 0) & (coverage > 123)
    return matched, tight


class HeadInk:
    def __init__(self):
        self.frames = deque(maxlen=48)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.travel = 0.

    def update(self, image, gray, mask, x0, dx, occ, score, moving, top, kick):
        if len(occ) < 480 or abs(dx) > .055 * len(occ):
            self.reset()
            return mask
        self.travel += dx
        origin = x0 - self.travel
        frames = self.frames
        frames.append((gray, (~mask).astype(np.uint8) * 255, origin, top, kick))
        if len(frames) <= 8 or not mask.any():
            return mask
        b, g, r = cv2.split(image)
        sat = cv2.max(b, cv2.max(g, r)) - cv2.min(b, cv2.min(g, r))
        pale = cv2.dilate(gray, np.ones((13, 15), np.uint8)) > 151
        strokes = cv2.blur(cv2.compare(gray, 97, cv2.CMP_LT), (19, 13)) > 33
        ink = mask & (sat < 34) & pale & strokes & (gray < 155) & (score < 4.8)
        ink[:1] &= score[:1] < 1
        lower = cv2.dilate(occ[None].astype(np.uint8), np.ones((1, 13), np.uint8))
        ink[-9:] &= lower == 0
        if np.count_nonzero(ink) < 6:
            return mask
        # Only columns with candidate ink need old image samples. Leave the
        # two-column silhouette margin plus the five-column blur radius,
        # so packing disjoint intervals cannot change any used vote. Keep
        # registration and the vertical median over the entire strip.
        wanted = cv2.dilate(ink.any(0)[None].view(np.uint8), np.ones((1, 15), np.uint8))[0]
        columns = np.flatnonzero(wanted) if cv2.countNonZero(wanted) < .65 * len(wanted) else None
        sample = gray if columns is None else gray.take(columns, axis=1)
        votes = np.zeros_like(sample)
        exact = np.zeros_like(sample)
        blocks = _blocks(gray)
        for lag in (8, 18, 32, 47):
            if lag >= len(frames):
                break
            match, close = _evidence(gray, frames[-1-lag], origin, top, kick, blocks, columns, sample)
            votes += match
            exact += close
        if columns is not None:
            full, tight = np.zeros_like(gray), np.zeros_like(gray)
            full[:, columns], tight[:, columns] = votes, exact
            votes, exact = full, tight
        agree = (votes >= 2) | ((votes == 1) & ((score < -.75) | ((score < 1) & (exact > 0))))
        # Never let dark jersey pixels stand in for an illuminated letter.
        # Veto newly revealed objects and near-black puck-like strokes.
        strong = (score > 3.5) & (votes == 0)
        fringe = cv2.dilate(strong.view(np.uint8), np.ones((5, 5), np.uint8)) > 0
        agree &= ~fringe
        # Moving pucks and soft shafts crossing dark letters need an
        # additional veto even at low foreground confidence.
        dip = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 1), np.uint8))
        flat = cv2.absdiff(cv2.blur(gray, (5, 1)), gray) < 4
        faint = (gray < 78) & (dip > 4) & (dip < 40) & flat
        streak = cv2.morphologyEx(faint.view(np.uint8), cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
        agree &= cv2.dilate(streak, np.ones((3, 3), np.uint8)) == 0
        if moving is not None:
            # Above a fixed rail, repeated motion triggers can cover lettering.
            # Override only when the pixel and its surroundings agree tightly.
            still = (exact >= 2) & (score < -.5) & (gray > 20)
            agree &= (moving == 0) | still
        return mask & ~(ink & agree)


