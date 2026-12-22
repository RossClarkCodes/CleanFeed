"""Recognize repeated, wine-coloured script printed on a white dasher."""
from __future__ import annotations

import cv2
import numpy as np


def clear_script(strip, mask, protected, score=None, moving=None):
    """Remove letter fragments above a goal without keying out net frames or uniforms."""
    if strip.shape[0] != 32 or strip.shape[1] < 480 or not mask.any():
        return mask
    # Inexpensive family gate. Ignore the coloured cap at the top of the strip.
    b, g, r = cv2.split(strip[4:-4:3, ::5].astype(np.int16))
    core = (r > 70) & (r < 150) & (b > 31) & (b - g >= 9) & (r - g > 46) & (r - b > 27)
    if cv2.countNonZero(core.view(np.uint8)) < core.size * .013:
        return mask
    b, g, r = cv2.split(strip.astype(np.int16))
    core = (r > 70) & (r < 150) & (b > 31) & (b - g >= 9) & (r - g > 46) & (r - b > 27)
    core[:2] = core[-2:] = False
    if not np.any(core & mask):
        return mask
    # Require exposed ink in the same run. A vertical goalpost alone cannot
    # qualify, and the bottom of the band must be substantially clear paper.
    width = strip.shape[1]
    size = max(13, round(.047 * width) | 1)
    active = core.sum(axis=0) >= 3
    run = cv2.morphologyEx(active[None].view(np.uint8), cv2.MORPH_CLOSE, np.ones((1, size), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(run)
    remove = np.zeros_like(mask)
    for x, _, w, _, _ in stats[1:]:
        if not .08 * width < w < .24 * width:
            continue
        region = np.s_[:, max(x - 6, 0):x+w+6]
        marks = core[region]
        ink = marks & ~mask[region]
        if ink.mean() < .038 or marks.mean() < .105:
            continue
        blue, green, red = b[region], g[region], r[region]
        paper = (blue > 149) & (green > 149) & (red > 149)
        if paper.mean() < .355 or paper[-4:].mean() < .30:
            continue
        # Keep pale, black and neutral material. A uniform, stick or net
        # post can interrupt a stroke, including the gap between two letters.
        match = (red > 61) & (blue > 23) & (blue - green > 2) & (red - green > 21) & (red - blue > 13)
        weak = (red > 52) & (blue > 19) & (blue - green >= 0) & (red - green > 16) & (red - blue > 10)
        other = (red < 46) | (blue < 18) | ((red < 111) & ~weak)
        near = cv2.dilate(other.view(np.uint8), np.ones((3, 3), np.uint8))
        # Stop guarding the netpost at the first light gap above it.
        # A short post should not keep ink high up the same column.
        touching = (red < 144) & (green < 110)
        base = touching[-4:].all(axis=0)
        supported = cv2.dilate(base[None].view(np.uint8), np.ones((1, 5), np.uint8))
        through = np.minimum.accumulate(touching[::-1], axis=0)[::-1]
        blocked = (supported != 0) & through
        allowed = cv2.dilate(marks.view(np.uint8), np.ones((7, 11), np.uint8)) != 0
        veto = protected[region]
        if score is not None and veto.any():
            # The broad shaft/helmet masks can also pick up exposed strokes.
            # Preserve motion, bright tape and all high confidence foreground.
            stroke = match & (red - green > 31) & (blue - green >= 6) & (red - blue >= 16)
            still = (score[region] < 3.7) & stroke
            if moving is not None:
                still &= moving[region] == 0
            veto = veto & ~still
        # Keep a larger margin around officials and raised sticks. Do not
        # widen near faces or dark jersey pixels with foreground support.
        shadow = ((red < 59) & ~weak) | ((red < 118) & (np.abs(red - green) < 16))
        near |= cv2.dilate(shadow.view(np.uint8), np.ones((5, 9), np.uint8))
        if score is not None:
            # Red armbands may share a hue with the print. Preserve them by
            # locating the adjoining neutral, dark silhouette and the warm trim.
            certain = score[region] >= 3.3
            neutral = (red < 125) & (blue < 139) & (np.abs(red - green) < 22)
            dark_body = cv2.blur((certain & neutral).astype(np.uint8) * 255, (9, 7)) > 38
            near |= cv2.dilate(dark_body.view(np.uint8), np.ones((13, 25), np.uint8))
            arm = (red > 85) & (red - green > 33) & (blue - green < 7) & (red - blue > 28)
            trim = cv2.blur((certain & arm).astype(np.uint8) * 255, (7, 5)) > 45
            near |= cv2.dilate(trim.view(np.uint8), np.ones((7, 13), np.uint8))
        # Very pale, tinted edges otherwise remain visible within the white panel.
        halo = (red > 136) & (red - green > 11) & (blue >= green) & (red - blue > 7)
        halo &= cv2.dilate(paper.view(np.uint8), np.ones((3, 5), np.uint8)) > 0
        if score is not None:
            strong = score[region] >= 3.3
            halo &= ~strong
            match &= ~strong | ((red - green > 36) & (blue - green >= 6) & (red - blue >= 14))
        remove[region] = (match | halo) & allowed & (near == 0) & ~blocked & ~veto
    remove[:1] = remove[-2:] = False
    if not remove.any():
        return mask
    return mask & ~remove

