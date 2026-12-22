"""Estimate which board columns are exposed, using the kickplate and surrounding play.

A small classifier trained on labelled ranges in rectified training broadcasts
can demote print incorrectly included by the silhouette mask. This is never a
standalone segmentation mask. Checks for moving objects take precedence.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def features(context, score, occ, height):
    """One example per column. Use multiple spatial supports in board units."""
    image = context.astype(np.uint8, copy=False)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(image)
    sat = cv2.max(cv2.max(b, g), r) - cv2.min(cv2.min(b, g), r)
    face = gray[16:48]
    edge = cv2.absdiff(gray[49:50], gray[45:46])[0]
    feats = [occ, edge, face.min(0), sat[16:48].max(0), score.max(0), score[26:].max(0),
             score[:5].max(0), (score > -.5).mean(0, dtype=np.float32), (face < 70).mean(0, dtype=np.float32)]
    for a, z in ((10, 16), (16, 20), (43, 48), (49, 52), (55, 63), (65, 79)):
        feats.extend([gray[a:z].mean(0, dtype=np.float32), gray[a:z].min(0), sat[a:z].mean(0, dtype=np.float32)])
    f = np.array(feats, np.float32)
    smoothed = np.empty((3 * len(f), f.shape[1]), dtype=np.float32)
    for i, scale in enumerate((.03, .16, .44)):
        block = smoothed[i * len(f):(i + 1) * len(f)]
        cv2.blur(f, (max(3, 2 * round(height * scale) + 1), 1), dst=block)
    return cv2.transpose(smoothed)


@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_name("ink.npz"), allow_pickle=False) as params:
        return [(params[f"w{i}"], params[f"b{i}"]) for i in range(3)]


_CUTOFF = -5.0


def _infer(x, reference=False):
    for i, (w, b) in enumerate(_weights()):
        x = cv2.gemm(x, w, 1, None, 0) if reference else x @ w
        x += b
        if i < 2:
            np.maximum(x, 0, out=x)
    return x.ravel()


def logits(x):
    # Different reduction orders can affect the last bits of a logit.
    # Repeat the original OpenCV path for a borderline decision.
    p = _infer(x)
    if (np.abs(p - _CUTOFF) < .001).any():
        return _infer(x, reference=True)
    return p


def exposed(context, score, occ, height):
    """Require agreement across a neighbourhood and an unobstructed rail."""
    f = features(context, score, occ, height)
    p = logits(f)
    # Dilation of the risk signal preserves marginal columns near a player.
    radius = max(5, round(.31 * height))
    danger = (p > _CUTOFF) | occ
    return cv2.dilate(danger[None].astype(np.uint8), np.ones((1, 2 * radius + 1), np.uint8))[0] == 0


def _exposed_candidates(context, score, occ, height, candidates):
    """Predict only near ink which could actually be erased.

    Leave a complete classifier and blur radius around each candidate.
    Gaps between these expanded intervals cannot affect any requested
    column. At the image edges OpenCV still sees the real endpoints.
    """
    radius = max(5, round(.31 * height))
    blocked = cv2.dilate(occ[None].view(np.uint8), np.ones((1, 2 * radius + 1), np.uint8))[0]
    eligible = candidates & (blocked == 0)
    if not eligible.any():
        return eligible
    margin = radius + max(1, round(.44 * height))
    used = cv2.dilate(eligible[None].view(np.uint8), np.ones((1, 2 * margin + 1), np.uint8))[0]
    cols = np.flatnonzero(used)
    if len(cols) > .7 * len(used) or len(used) >= 32767:
        return exposed(context, score, occ, height)
    if cols[-1] - cols[0] + 1 == len(cols):
        area = slice(cols[0], cols[-1] + 1)
        pixels, data = context[:, area], score[:, area]
    else:
        # Map the same columns for every row. Packing the narrow regions
        # saves three large blurs and two dense layers over the whole rink.
        grid = np.empty((len(context), len(cols), 2), np.int16)
        grid[:, :, 0] = cols
        grid[:, :, 1] = np.arange(len(context))[:, None]
        pixels = cv2.remap(context, grid, None, cv2.INTER_NEAREST)
        data = cv2.remap(score, grid[:len(score)], None, cv2.INTER_NEAREST)
    # Matrix kernels may accumulate in another order at a shorter width.
    # Use the original full-width path on decisions near the threshold.
    p = _infer(features(pixels, data, occ[cols], height))
    if (np.abs(p - _CUTOFF) < .002).any():
        return exposed(context, score, occ, height)
    danger = (p > _CUTOFF).view(np.uint8)
    eligible[cols] &= cv2.dilate(danger[None], np.ones((1, 2 * radius + 1), np.uint8))[0] == 0
    return eligible


def filter_print(context, score, occ, height, mask, gray, changes):
    """Refine only isolated foreground errors within a well resolved panel."""
    if height < 31 or height > 105 or mask.shape[1] < 480 or not mask.any():
        return mask
    # Restrict the intervention to dense lettering. Small dark objects in
    # open space can be pucks, including when there is no motion estimate.
    dark = (gray < 154).astype(np.uint8)
    density = cv2.boxFilter(dark, cv2.CV_16U, (31, 21), normalize=False)
    remove = (mask > 0) & (density >= 65)
    # A black puck on dark print need only be a few levels below its
    # surroundings. Leave the original guard in charge of dark interiors.
    dark_panel = cv2.erode((gray < 94).view(np.uint8), np.ones((9, 11), np.uint8))
    remove &= cv2.dilate(dark_panel, np.ones((5, 7), np.uint8)) == 0
    if changes is not None:
        remove &= cv2.dilate(changes, np.ones((7, 9), np.uint8)) == 0
    # Do not launch the classifier when all candidate pixels are protected.
    if remove.any():
        remove &= _exposed_candidates(context, score, occ, height, remove.any(0))[None, :]
        mask[remove] = 0
    return mask
