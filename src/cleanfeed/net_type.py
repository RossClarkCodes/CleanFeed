"""Clear isolated remnants of neutral lettering separated from a red goal by bright board."""

import cv2
import numpy as np


def clear_net_type(strip, mask, protected, score, moving, context):
    if context is None or len(strip) != 32 or strip.shape[1] < 480 or not mask.any():
        return mask
    b, g, r = cv2.split(context[49:71].astype(np.int16))
    red = (r - g > 26) & (r - b > 24) & (b - g > -34) & (g < 162)
    # A curved crossbar can span different rows after the board is rectified.
    columns = red.any(0, keepdims=True).view(np.uint8)
    runs = cv2.morphologyEx(columns, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    bars = cv2.morphologyEx(runs, cv2.MORPH_OPEN, np.ones((1, 41), np.uint8))
    if not cv2.countNonZero(bars):
        return mask
    _, _, stats, _ = cv2.connectedComponentsWithStats(bars)
    out = mask
    for x, _, w, _, _ in stats[1:]:
        if w > 250 or np.count_nonzero(red[:, x : x + w]) < 1.55 * w:
            continue
        left = max(0, x - 50)
        right = min(strip.shape[1], x + w + 50)
        region = np.s_[:, left:right]
        face = strip[region].astype(np.uint8)
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        kept = mask[region]
        dark = gray < 142
        if not np.any(dark & kept):
            continue
        # Join adjacent letters to check the paper above and below the entire word.
        joins = cv2.morphologyEx(dark.view(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
        _, labels, groups, _ = cv2.connectedComponentsWithStats(joins)
        for k, (u, v, a, d, count) in enumerate(groups[1:], 1):
            if v < 4 or v + d > 28 or a < 29 or d < 7 or d > 18 or count < 110:
                continue
            if u + a < x - left - 12 or u > x - left + w + 12:
                continue
            part = labels == k
            hit = dark & kept & part
            if np.count_nonzero(hit) < 4 or np.count_nonzero(part & dark & ~kept) < 62:
                continue
            if score[region][hit].max() > 3.2 or np.ptp(face[part], axis=1).max() > 21:
                continue
            # A player or stick reaching in from either rail should interrupt a margin.
            if gray[v - 2 : v, u : u + a].min() < 142 or gray[v + d : v + d + 2, u : u + a].min() < 142:
                continue
            _, chars, shape, _ = cv2.connectedComponentsWithStats((part & dark).view(np.uint8))
            tall = (shape[:, 3] >= 7) & (shape[:, 2] >= 4)
            tall[0] = False
            if np.count_nonzero(tall) < 2:
                continue
            letters = tall[chars]
            clear = cv2.dilate(letters.view(np.uint8), np.ones((3, 3), np.uint8)) > 0
            # Never recruit a short, detached mark or a near-black puck touching type.
            clear &= (letters | ~dark) & (gray > 28)
            clear &= kept & ~protected[region] & (score[region] < 3.2)
            if moving is not None:
                clear &= moving[region] == 0
            if clear.any():
                if out is mask:
                    out = mask.copy()
                out[region][clear] = False
    return out
