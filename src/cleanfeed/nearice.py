"""Near-side prints viewed through the uprights of the spectator glass."""
import cv2
import numpy as np

from .gold import gold_patch, gold_reference
from .rose import rose_patch, rose_reference


def _ink(img, word):
    b, g, r = cv2.split(img)
    if word:
        return ((cv2.subtract(b, r) > 25) & (cv2.subtract(b, g) > 12)
                & (cv2.subtract(g, r) > 4) & (b > 170) & (r > 100))
    return ((cv2.subtract(r, b) > 36) & (cv2.subtract(r, g) > 36)
            & (cv2.absdiff(g, b) < 19) & (r > 170) & (g > 75))


def near_kind(image):
    """Classify the reviewed near-side print before processing any frames."""
    if gold_reference(image):
        return "gold"
    if rose_reference(image):
        return "rose"
    h, w = image.shape[:2]
    if w > 5 * h and w >= 150 and _ink(image, True).mean() > .11:
        return 'word'
    if 1.75 * h < w < 2.9 * h and w >= 90:
        b, g, r = cv2.split(image[h // 2:])
        indigo = (cv2.subtract(b, r) > 30) & (cv2.subtract(b, g) > 30) & (cv2.absdiff(g, r) < 17)
        red = _ink(image[:h // 2], False).mean()
        if (w > 2.1*h and red > .15 and indigo.mean() > .15) or (red > .18 and indigo.mean() > .09):
            return 'oval'


def near_patch(target, small, g, scale, boxes):
    if target.near == "gold":
        return gold_patch(target, small, g, scale, boxes)
    if target.near == "rose":
        return rose_patch(target, small, g, scale, boxes)
    word = target.near == 'word'
    top = max(24, round((.79 if word else .68) * len(small)))
    if top + 10 >= len(small):
        return None
    src = small[top:]
    dots = _ink(src, word).astype(np.uint8)
    # Close short interruptions from spectators' glass and the officials.
    dilation = cv2.dilate(dots, np.ones((5, 31), np.uint8))
    contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        # A known colour cap can remain identifiable through a side
        # crop even when some of the letters are outside the picture.
        crop = x == 0 or x + w == src.shape[1]
        follow = (not word and target.fade >= 3 and bool(target.near_edges) and crop
                  and abs((x if x else x+w) - target.near_edges[-1][0 if x else 1]) < 24)
        if y < 7 or not (73 if word else 32 if follow else 54) < w < (306 if word else 162):
            continue
        yy, xx = np.nonzero(dots[y:y+h, x:x+w])
        if len(xx) < (135 if word else 96 if follow else 175):
            continue
        width = int(np.ptp(xx)) + 1
        center = .5 * (xx.min() + xx.max())
        count = len(xx) / width
        axis = xx - xx.mean()
        slope = np.dot(axis, yy - yy.mean()) / max(1., np.dot(axis, axis))
        residual = yy - (xx - center) * slope
        extent = np.ptp(residual)
        if word:
            if abs(slope) > .15 or not 1.9 < count < 7 or extent > 18 or width < 49:
                continue
        else:
            if (abs(slope) > .23 or not 3.4 < count < 12
                    or not (4 if follow else 6) < extent < 21 or width < (15 if follow else 32)):
                continue
        left, right = max(0, x + int(xx.min()) - 16), min(640, x + int(xx.max()) + 17)
        t = top + y - 7
        bottom = min(len(small), top + y + h + (7 if word else 36))
        rect = tuple(round(k * scale) for k in (left, t, right, bottom))
        x0, y0, x1, y1 = rect
        start, end = max(0, x0 - g.x0), min(g.width, x1 - g.x0)
        if start >= end or y0 < g.kick_bottom[start:end].max() + 8 * scale:
            continue
        if any(x0 < xr and x1 > xl and y0 < yb and y1 > yt for xl, yt, xr, yb in boxes):
            continue
        img = small[t:bottom, left:right]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        b, green, r = cv2.split(img)
        ice = (gray > 196) & (gray < 244) & (cv2.absdiff(b, r) < 16)
        if ice.mean() < .22 or (gray < 100).mean() > .24:
            continue
        # A support must extend above the print. Preserve it even where
        # the transparent edge takes on the colour of the ad behind it.
        lo, hi = max(0, left - 68), min(640, right + 68)
        above = cv2.cvtColor(small[t-11:t+5, lo:hi], cv2.COLOR_BGR2GRAY)
        columns = (above < 191).sum(axis=0) >= 11
        spans = np.diff(np.flatnonzero(np.diff(np.pad(columns.astype('i1'), 1))).reshape(-1, 2))
        posts = columns[left-lo:right-lo]
        if not np.any((spans >= 2) & (spans <= 9)) or columns.mean() > .32:
            continue
        dx = np.arange(img.shape[1], dtype=np.float32) + np.float32(left - x - center)
        dy = np.arange(len(img), dtype=np.float32)[:, None] - 7 - dx * np.float32(slope)
        if word:
            valid = ((cv2.subtract(b, r) > 13) & (cv2.subtract(b, green) > 9)
                     & (b > 163) & (r > 102) & (cv2.subtract(r, green) < 9) & (abs(dy - residual.mean()) < 9))
            mask = cv2.dilate(valid.astype('uint8') * 255, np.ones((5, 7), np.uint8))
            floor, threshold = 104, 158
        else:
            dy -= residual.mean()
            red = cv2.subtract(r, green) > 24
            blue = (cv2.subtract(b, green) > 24) & (cv2.absdiff(green, r) < 24)
            middle = (dy > 6) & (dy < 18) & (abs(dx) <= width / 2 + 5)
            text = middle & (gray > 84) & (gray < 174) & (cv2.absdiff(b, r) < 19) & ~posts
            clipped = bottom == len(small) and np.max(dy) < 16
            bottom_arc = clipped and width > 44 and count >= 6.4 and posts.sum() >= 3
            red_tip = clipped and follow and count > 4 and width >= 44
            side_tip = follow and not clipped and count > 6 and (blue & (dy > 15) & (dy < 36)).sum() >= 32
            if text.sum() < 36 and not (bottom_arc or red_tip or side_tip):
                continue
            valid = ((red & (abs(dy) < 10)) | text | (blue & (dy > 15) & (dy < 36)))
            # Cover the thin oval rim bordering both colour bands.
            if width > 65:
                radius = width * .59
                center_y = width * .126
                valid |= ((dx / radius)**2 + ((dy - center_y) / (radius * .414))**2 < 1.07)
            mask = cv2.dilate(valid.astype('uint8') * 255, np.ones((5, 9), np.uint8))
            floor, threshold = 70, 82
        # Preserve dark continuous vertical occluders and their sloping edges.
        block = cv2.morphologyEx(cv2.compare(gray, 181, cv2.CMP_LT), cv2.MORPH_OPEN, np.ones((13, 1), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
        mask[(gray < 85) | ((block != 0) & (cv2.absdiff(b, r) < 23))] = 0
        mask[:, posts] = 0
        # Smooth fade near picture edges when little of the print remains.
        visible = 1.
        if left == 0 or right == 640:
            visible = np.clip((width - (48 if word else 31)) / 37., 0., 1.)
        if not word and clipped:
            visible = min(visible, np.clip((count - 6.4) / 2, 0., 1.))
        if not word and target.exporting and (follow or bottom_arc) and width >= 18:
            visible = min(1., (width-12)/14., max(0., (count-3.5)/2.))
        if visible < 1:
            cv2.convertScaleAbs(mask, dst=mask, alpha=visible)
        alpha = cv2.GaussianBlur(mask, (3, 3), .7)
        alpha[:, posts] = 0
        # Sample above each column, preserving the moving spotlight on the ice.
        band = small[t-7:t+6, left:right]
        light = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        good = (light > 198).astype(np.float32)
        sample = cv2.boxFilter(band.astype(np.float32) * good[:, :, None], -1, (17, 13))[6:7]
        weight = cv2.blur(good, (17, 13))[6:7, :, None]
        ambient = np.float32(cv2.mean(img, mask=ice.astype('uint8'))[:3])
        shade = np.broadcast_to((sample + .06 * ambient) / (weight + .06), img.shape).copy()
        # Reduce reflected ink on pale translucent uprights. Copy only the
        # neutral tint from the clean part of the same support directly above.
        uprights = above[:, left-lo:right-lo].mean(axis=0)
        pale = posts & (uprights > 145)
        if pale.any():
            tinted = (cv2.absdiff(b, r) > 27) & pale & valid & (gray > 118)
            yy, xx = np.nonzero(tinted)
            shade[yy, xx] = uprights[xx, None]
            alpha[tinted] = int(190 * visible)
        target.confidence = .91
        return rect, np.full(img.shape, floor, np.uint8), alpha, threshold, shade
    return None
