"""Separate the black field of a wave badge from a helmet crossing its lower edge."""

import cv2
import numpy as np


def clear_wave(strip, mask, protected, moving):
    if len(strip) != 32 or strip.shape[1] < 700 or not mask.any():
        return mask
    image = strip.astype(np.uint8, copy=False)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edge = (gray[4:8] < 51).sum(0) >= 2
    solid = cv2.morphologyEx(edge[None].view(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(solid)
    out = mask
    for x, _, w, _, _ in stats[1:]:
        if not 9 <= w <= 49 or x < 5 or x + w + 5 >= gray.shape[1]:
            continue
        span = np.s_[:, x : x + w]
        ink = gray[span]
        if not mask[span].any() or np.mean(ink[2] > 110) < 0.57:
            continue
        if not 0.19 < np.mean(ink[9:17] > 101) < 0.57 or np.mean(ink[17:23] < 39) < 0.23:
            continue
        if np.mean(ink[22:29] < 39) < 0.03 or np.mean(np.ptp(image[4:8, x : x + w], axis=2) < 20) < 0.90:
            continue
        # The side of the badge borders white paper. Require a dark vertical
        # frame and the curved pale stroke below the row of reversed lettering.
        left = gray[6:19, x - 5 : x - 2].mean() > 145 and (ink[6:19, :2] < 45).mean() > 0.55
        right = gray[6:19, x + w + 2 : x + w + 5].mean() > 145 and (ink[6:19, -2:] < 45).mean() > 0.55
        wave = ((ink[20:26] >= 80) & (np.minimum(ink[22:28], ink[23:29]) < 38) & (np.minimum(ink[17:23], ink[18:24]) < 40)).any(0)
        if np.count_nonzero(wave) < 3:
            continue
        # A partially revealed badge must show a continuous wave against a
        # clean outside border. Do not infer the side hidden by a player.
        strong = (
            gray[6:19, x + w + 2 : x + w + 5].mean() > 165
            and (ink[6:19, -2:] < 45).mean() > 0.38
            and wave.mean() > 0.35
            and (ink[4:8] < 45).mean() > 0.78
        )
        if w < 21 and not strong:
            continue
        right |= strong
        if not (left or right):
            continue
        # Include the antialiased outside edge only on the exposed side.
        x0, x1 = x - int(left), x + w + int(right)
        span = np.s_[:, x0:x1]
        ink = gray[span]
        sat = np.ptp(image[span], axis=2)
        core = (ink < 34) & (sat < 21)
        upper = cv2.morphologyEx(core.view(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8), borderValue=0)

        bridge = cv2.morphologyEx(core.view(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8), borderValue=0)
        middle = ((ink >= 39) & (ink <= 99)).astype(np.uint8)
        dense = cv2.blur(middle * 255, (7, 5)) > 141
        near = cv2.dilate(dense.view(np.uint8), np.ones((3, 3), np.uint8)) > 0
        allowed = cv2.dilate(core.view(np.uint8), np.ones((3, 3), np.uint8)) > 0
        fill = (bridge != 0) | ((upper != 0) & allowed) | (allowed & (ink < 123))
        clear = core | (fill & ~near)
        if left:
            clear[:, :2] |= (ink[:, :2] < 130) & allowed[:, :2]
        if right:
            clear[:, -2:] |= (ink[:, -2:] < 130) & allowed[:, -2:]
        # A dark post, helmet or shaft rising from below must retain its outline.
        connected = np.minimum.accumulate((ink < 42)[::-1], axis=0)[::-1]
        clear &= cv2.dilate(connected.view(np.uint8), np.ones((3, 3), np.uint8)) == 0
        clear[:3] = False
        clear[30:] = False
        clear &= mask[span] & ~protected[span] & (sat < 24)
        if moving is not None:
            clear &= moving[span] == 0
        if clear.any():
            if out is mask:
                out = mask.copy()
            out[span][clear] = False
    return out
