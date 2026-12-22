"""Detect the gold and blue oval on the near side through glass supports."""

import cv2
import numpy as np


def _tones(image):
    b, g, r = cv2.split(image.astype(np.int16))
    gold = (r > 170) & (g - b > 25) & (r - g > 10) & (r - g < 49) & (b > 83)
    blue = (b - r > 24) & (b - g > 9) & (b > 127) & (r > 72) & (r < 158)
    return gold, blue


def gold_reference(image):
    h, w = image.shape[:2]
    if not (90 < w < 160 and 1.65 * h < w < 2.5 * h):
        return False
    yellow, blue = _tones(image)
    return (
        yellow.mean() > 0.13
        and blue.mean() > 0.054
        and yellow[:, : w // 3].mean() > 0.12
        and yellow[:, -w // 3 :].mean() > 0.12
        and blue[:, w // 3 : -w // 3].mean() > 0.14
    )


def _seam(small, left, right, top, bottom, shade):
    """Continue a visible glass seam between its two exposed ends."""
    start = max(0, left - 21)
    end = min(small.shape[1], right + 21)
    gray = cv2.cvtColor(small[top:bottom, start:end], cv2.COLOR_BGR2GRAY)
    stroke = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 1), np.uint8))
    stroke[gray < 152] = 0
    ends = []
    mid = len(gray) // 2 + 3
    for x, r in ((start, left + 5), (right - 5, end)):
        if r - x < 11:
            return
        strength = stroke[:, x - start : r - start].mean(1)
        y = strength[mid - 10 : mid + 12].argmax() + mid - 10
        if strength[y] < 5:
            return
        ends.append(((x + r) / 2, y, strength[y]))
    (x, y, a), (u, v, b) = ends
    if abs(y - v) > (u - x) * 0.12:
        return
    along = (np.arange(left, right, dtype=np.float32) - x) / (u - x)
    dy = np.arange(len(gray), dtype=np.float32)[:, None] - (y + (v - y) * along)
    line = np.exp(-dy * dy / 0.95) * min(25.0, (a + b) * 0.6)
    shade -= line[..., None]


def gold_patch(target, small, g, scale, boxes):
    top = round(0.59 * len(small))
    if len(small) < 90:
        return None
    yellow, blue = _tones(small[top:])
    if cv2.countNonZero(yellow.view(np.uint8)) < 470:
        return None
    marks = (yellow | blue).view(np.uint8)
    full = cv2.morphologyEx(marks, cv2.MORPH_CLOSE, np.ones((5, 13), np.uint8))
    contours, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if not (36 <= w <= 160 and 23 <= h <= 70 and y >= 5):
            continue
        roi = np.s_[y : y + h, x : x + w]
        if yellow[roi].sum() < 470 or blue[roi].sum() < 73:
            continue
        clipped = x == 0 or x + w == 640
        if not clipped and (w < 59 or w < 1.7 * h or w > 3.7 * h):
            continue
        if not clipped and (blue[roi].mean() < 0.072 or yellow[roi].mean() < 0.17):
            continue
        left, right = max(0, x - 10), min(640, x + w + 10)
        t, bottom = max(top, top + y - 12), min(len(small), top + y + h + 9)
        rect = tuple(round(v * scale) for v in (left, t, right, bottom))
        x0, y0, x1, y1 = rect
        i, j = max(0, x0 - g.x0), min(g.width, x1 - g.x0)
        edge = g.kick_bottom[i:j] if i < j else g.kick_bottom
        if y0 < edge.max() + 9 * scale:
            continue
        if any(x0 < xr and x1 > xl and y0 < yb and y1 > yt for xl, yt, xr, yb in boxes):
            continue
        img = small[t:bottom, left:right]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sat = np.ptp(img, axis=2)
        ice = (gray > 182) & (gray < 235) & (sat < 20)
        # A bright, opaque broadcast graphic can cover one end of the oval.
        if ice.mean() < 0.13 or cv2.countNonZero(cv2.compare(gray, 242, cv2.CMP_GT)) > 35:
            continue
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [cv2.convexHull(contour)], -1, 255, -1, offset=(-left, top - t))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        # Preserve neutral supports and dark equipment as they cross the mark.
        neutral = ((sat < 27) & (gray < 175)).view(np.uint8)
        posts = cv2.morphologyEx(neutral, cv2.MORPH_OPEN, np.ones((11, 1), np.uint8))
        # A short upright is brighter and narrower than a full glass joint.
        ridge = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 11), np.uint8))
        thin = (ridge > 19) & (gray < 168)
        runs = cv2.morphologyEx(thin.view(np.uint8), cv2.MORPH_OPEN, np.ones((13, 1), np.uint8))
        posts |= runs & runs[-1:]
        foreign = (gray < 98) | (sat > 122) | ((img[:, :, 0] < 79) & (img[:, :, 2] > 160))
        foreign = cv2.dilate(foreign.view(np.uint8), np.ones((3, 3), np.uint8))
        # Restrict interior changes to printed colours and narrow holes in them.
        # Broad neutral regions are possible white jerseys, not white lettering.
        dots = marks[t - top : bottom - top, left:right]
        allowed = cv2.dilate(dots, np.ones((9, 9), np.uint8))
        mask[(foreign > 0) | (posts > 0) | (allowed == 0)] = 0
        alpha = cv2.GaussianBlur(mask, (3, 3), 0.65)
        alpha[foreign > 0] = 0
        if clipped:
            cv2.convertScaleAbs(alpha, dst=alpha, alpha=min(1.0, max(0.0, (w - 35) / 33)))
        sample = ice & (mask == 0)
        outside = sample & (gray > 186) & (sat < 16)
        if outside.sum() < 60:
            continue
        mean = np.float32(cv2.mean(img, mask=outside.view(np.uint8))[:3])
        vals = img.astype(np.float32) - mean
        vals[~outside] = 0.0
        weight = cv2.blur(outside.astype(np.float32), (51, 29))
        shade = cv2.blur(vals, (51, 29)) / np.maximum(0.03, weight[..., None])
        shade = cv2.blur(shade, (9, 9)) + mean
        _seam(small, left, right, t, bottom, shade)
        limit = np.full_like(img, 83)
        target.confidence = 0.93
        return rect, limit, alpha, 119, shade
    return None
