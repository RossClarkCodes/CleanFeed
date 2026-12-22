"""Recover stacked pale-yellow and rose lettering through the near glass."""
import cv2
import numpy as np


def _tones(image):
    b, g, r = cv2.split(image.astype(np.int16))
    gold = (g - b > 33) & (r - b > 42) & (r - g < 27) & (r > 172) & (b > 85)
    rose = (r - g > 27) & (b - g > 5) & (r - b > 15) & (r > 150) & (b > 100)
    return gold, rose


def rose_reference(image):
    h, w = image.shape[:2]
    if not (75 < w < 135 and 1.9 * h < w < 2.7 * h):
        return False
    gold, rose = _tones(image)
    return (gold[:h//2, w//4:-w//4].mean() > .2 and rose[h//2:].mean() > .067
            and gold[-h//4:].mean() < .01 and rose[:h//3].mean() < .01)


def rose_patch(target, small, g, scale, boxes):
    """Require a horizontal rose word directly below an isolated gold emblem."""
    top = round(.65 * len(small))
    gold, rose = _tones(small[top:])
    if rose.sum() < 78 or gold.sum() < 165:
        return None
    closed = cv2.morphologyEx(gold.view(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 12), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    for x, y, w, h, area in stats[1:]:
        if not (29 <= w <= 66 and 11 <= h <= 27 and area > 195 and 1.47 * h < w < 3.7 * h):
            continue
        cx = int(x + w//2)
        left, right = max(0, cx - 65), min(640, cx + 65)
        t, bottom = max(0, top + y - 8), min(len(small), top + y + h + 26)
        region = rose[y + h - 2:y + h + 22, left:right]
        yy, xx = np.nonzero(region)
        if len(xx) < 78 or np.ptp(xx) < 44 or np.ptp(xx) > 112:
            continue
        if abs(np.mean(xx) + left - cx) > (31 if bottom == len(small) else 19) or np.std(yy) > 7.2:
            continue
        rect = tuple(round(n * scale) for n in (left, t, right, bottom))
        x0, y0, x1, y1 = rect
        start, end = max(0, x0 - g.x0), min(g.width, x1 - g.x0)
        if start >= end or y0 < g.kick_bottom[start:end].max() + 12 * scale:
            continue
        if any(x0 < xr and x1 > xl and y0 < yb and y1 > yt for xl, yt, xr, yb in boxes):
            continue
        img = small[t:bottom, left:right]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sat = np.ptp(img, axis=2)
        ice = (gray > 180) & (gray < 237) & (sat < 18)
        if ice.mean() < .17:
            continue
        posts = cv2.morphologyEx(((gray < 161) & (sat < 32)).view(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((13, 1), np.uint8))
        if posts.sum() < 30:
            continue
        b, green, red = cv2.split(img.astype(np.int16))
        use = (green - b > 15) & (red - b > 21) & (red - green < 32)
        dx = np.arange(right - left)[None] + left - cx
        dy = np.arange(len(img))[:, None] - 8
        use &= (abs(dx) < w * .65) & (dy >= -2) & (dy <= h + 3)
        text = (red - green > 14) & (red - b > 8) & (b - green > 1)
        use |= text & (abs(dx) < 60) & (dy >= h - 5)
        mask = cv2.dilate(use.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        ellipse = ((dx / (.49 * w)) ** 2 + ((dy - .5 * h) / (.49 * h)) ** 2) < 1.
        mask[ellipse] = 255
        other = (gray < 89) | (red - green > 102) | (b < 83) | ((gray < 118) & (sat < 30))
        other = cv2.dilate(other.view(np.uint8), np.ones((3, 3), np.uint8))
        alpha = cv2.GaussianBlur(mask, (3, 3), .68)
        alpha[(other > 0) | (posts > 0)] = 0
        clean = ice & (mask == 0)
        if clean.sum() < 100:
            continue
        mean = np.float32(cv2.mean(img, mask=clean.view(np.uint8))[:3])
        target.confidence = .9
        return rect, np.full_like(img, 85), alpha, 115, mean
    return None
