"""Opt-in rink-specific ice sponsorship tracking. No timeline or future frames.

Locate approved references at low resolution. Align each original template to the
current picture, never to a previously painted frame. Only matching printed ink
is eligible for cleaning. Leave the rest of the ice, including rink markings, alone.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import numpy as np

from .geometry import BoardGeometry
from .nearice import near_kind, near_patch
from .oval import add_oval

# Searches are synchronous from the caller's perspective. The shared pool
# starts at most two workers, lazily, even with both preview and export open.
_SEARCH_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cleanfeed-ice")

WIDTH = 640
_INV = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
_KERNEL = np.ones((3, 3), np.uint8)


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _ice_side(g, scale, left, t, shape):
    """Sample the local kickplate under a diagonal sponsor with room for feathering."""
    h, w = shape
    x = np.rint((left + np.arange(w) + .5) * scale - .5).astype(int) - g.x0
    edge = g.kick_bottom[x.clip(0, g.width - 1)] / scale
    edge = cv2.dilate(edge[None], np.ones((1, 5), np.uint8))[0]
    return ((np.arange(t, t + h)[:, None] > edge + 4)
            & (x >= 0) & (x < g.width))


def _glass_posts(small, left, top, shape):
    """Protect narrow posts extending through the near-side glass and across the print."""
    h, w = shape
    x0, y0 = max(0, left - 8), max(0, top - 24)
    gray = _gray(small[y0:top+h+24, x0:left+w+8])
    # Vertical strokes in the logo itself are usually short. Require a line to
    # continue above or below the lettering and allow one pixel of camera tilt.
    line = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 9), np.uint8))
    line = cv2.dilate(cv2.compare(line, 17, cv2.CMP_GT), np.ones((1, 3), np.uint8))
    sustained = cv2.blur(line, (1, 31), borderType=cv2.BORDER_CONSTANT)
    posts = cv2.compare(sustained, 156, cv2.CMP_GT)
    posts = cv2.dilate(posts, np.ones((23, 1), np.uint8))
    u, v = left - x0, top - y0
    return posts[v:v+h, u:u+w]


class _Sponsor:
    def __init__(self, image):
        if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
                or not 12 <= image.shape[0] <= 150 or not 20 <= image.shape[1] <= 260):
            raise ValueError("An ice sample must be a small BGR crop at 640px frame width")
        self.image = image
        self.exporting = False
        self.oval = False
        self.red_script = False
        self.violet_arc = False
        self.glass_panel = False
        self.near = near_kind(image)
        self.gray = _gray(image)
        self.h, self.w = self.gray.shape
        self.size = (self.w, self.h)
        coarse = cv2.resize(self.gray, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA)
        self.search_templates = []
        for scale in (1., .84, 1.16):
            t = coarse if scale == 1 else cv2.resize(coarse, None, fx=scale, fy=scale)
            t = np.maximum(t, 138)
            mini = cv2.resize(t, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            self.search_templates.append((t, mini))
        self.pts = cv2.goodFeaturesToTrack(self.gray, 64, .016, 3, blockSize=3)
        border = np.concatenate((self.gray[[0, -1]].ravel(), self.gray[:, [0, -1]].ravel()))
        white = np.median(border)
        ink = (self.gray < white - 27).astype(np.uint8) * 255
        if (self.pts is None or len(self.pts) < 6 or white < 155 or np.mean(border < white - 22) > .08
                or not .035 < np.mean(ink > 0) < .56):
            raise ValueError("Choose an unobstructed logo with clean ice on all four sides")
        # A line or dot can graze the calibration box. Remove every connected
        # component touching the crop boundary before growing the ink mask.
        _, labels = cv2.connectedComponents(ink)
        edge = np.unique(np.concatenate((labels[[0, -1]].ravel(), labels[:, [0, -1]].ravel())))
        ink[np.isin(labels, edge)] = 0
        self.region = cv2.dilate(ink, _KERNEL, iterations=2)
        self.region[:1] = self.region[-1:] = 0
        self.region[:, :1] = self.region[:, -1:] = 0
        self.ink = (self.gray < white - 28) & (ink > 0)
        if np.count_nonzero(self.ink) < 18:
            raise ValueError("No isolated ink in this reference crop")
        self.neutral = np.mean(np.ptp(image[self.ink], axis=1) < 16) > .9
        self.red_ink = np.mean(cv2.subtract(image[:, :, 2], image[:, :, 1])[self.ink] > 39) > .9
        # A pale blue wordmark can produce several consecutive post-like
        # vertical edges. Keep this exception specific to that ink family.
        blue, green, red = cv2.split(image)
        pale_blue = (blue > 169) & (red > 106) & (green > red) & (blue > green)
        self.blue_ink = (
            np.mean((pale_blue & (cv2.subtract(blue, red) > 26))[self.ink]) > .90
            and np.percentile(self.gray, 1) > 150)
        self.ink_xy = np.argwhere(self.ink)[:, ::-1].astype(np.float32).reshape(-1, 1, 2)
        # A diagonal reference can span ice and boards. Curved venue
        # lettering can surround a team crest. Ignore the empty part
        # of these references for localization. The usual keypoint
        # and ink checks still have to agree at full tracking resolution.
        self.support = {}
        xy = self.ink_xy[:, 0]
        # On either side of an oval, distance from its middle row predicts
        # the horizontal position of each letter. Do not relax the guard
        # for straight, sparse lettering.
        distance = (xy[:, 1] - self.h / 2) ** 2
        self.arc = (min(self.w, self.h) >= 72 and self.ink.mean() < .115 and self.region.mean() < 82
                    and np.ptp(distance) > 0 and np.ptp(xy[:, 0]) > 0
                    and abs(np.corrcoef(xy[:, 0], distance)[0, 1]) > .75)
        if self.arc or (np.ptp(xy[:, 0]) and np.ptp(xy[:, 1]) and abs(np.corrcoef(xy.T)[0, 1]) > .65):
            for pair in self.search_templates:
                for template in pair:
                    self.support[template.shape] = cv2.resize(self.region, template.shape[::-1])
        # Cool, low-chroma lettering can cross a glass support without
        # meeting the stronger "pale blue" test for vertical strokes.
        blue_gap = cv2.subtract(blue, cv2.max(green, red))
        long_diagonal = bool(self.support and not self.arc and self.w >= max(90, 2 * self.h))
        self.cool_ink = (long_diagonal and not self.blue_ink
                         and np.mean((blue_gap[self.ink] > 9) & (red[self.ink] > 100)) > .92)
        # A dense charcoal wordmark often straddles the default 83-level
        # cutoff. Classify once from the reference, never from a passing
        # skater. Limit the exception to diagonal, low-chroma dark print.
        self.charcoal = (long_diagonal and 73 <= np.percentile(self.gray[self.ink], 1) < 90
                         and np.mean((self.gray[self.ink] < 111)
                                     & (np.ptp(image[self.ink], axis=1) < 18)) > .38)
        # Thin, compact blue lettering may be crossed by a motion-blurred
        # stick whose shaft blends into the print between the blade and glove.
        self.compact_blue = (bool(self.support) and not self.arc and self.w <= 90
                             and np.mean(blue_gap[self.ink] > 8) > .82
                             and np.percentile(self.gray[self.ink], 1) > 125)
        # Some two-tier marks include much darker type below a red emblem.
        # Antialiasing at thumbnail size conceals the darkest native ink.
        mid = self.h // 2
        dark_type = self.ink & (self.gray < 115) & (np.ptp(image, axis=2) < 20)
        red_cap = self.ink & (cv2.subtract(red, cv2.max(green, blue)) > 44)
        self.paired_type = (red_cap[:mid].mean() > .20 and dark_type[mid:].mean() > .02
                            and not dark_type[:mid].any()
                            and np.ptp(np.where(dark_type)[1]) > .56 * self.w)
        self.entry_side = 0
        if long_diagonal and (self.cool_ink or self.red_ink):
            self.entry_side = 1 if np.corrcoef(xy.T)[0, 1] > 0 else -1
        self.white = white
        self.faint = np.percentile(self.gray, 1) > 150
        self.faint_diagonal = self.neutral and self.faint and long_diagonal
        self.corners = np.float32([[0, 0], [self.w, 0], [0, self.h], [self.w, self.h]])
        self.reset()

    def reset(self):
        self.matrix = None
        self.velocity = np.zeros(2, np.float32)
        self.misses = self.age = self.fade = 0
        if self.near:
            self.near_edges = deque(maxlen=10)
        self.shade = None
        self.speed = 0.

    def _find(self, coarse, mini, top):
        # Restrict the search to the ice. A match on the boards is never actionable.
        best, guess = .59, None
        for t, hint in self.search_templates:
            h, w = t.shape
            if coarse.shape[0] - top < h or coarse.shape[1] < w:
                continue
            # Find a candidate cheaply, then confirm it on the original search grid.
            if h >= 10 and w >= 16 and len(mini) - top // 2 >= len(hint):
                rough = self._scores(mini[top//2:], hint)
                _, score, _, (x, y) = cv2.minMaxLoc(rough)
                if score < .43:
                    continue
                u, v = 2*x, 2*(y + top//2)
                x0, y0 = max(0, u-6), max(top, v-6)
                search = coarse[y0:v+h+6, x0:u+w+6]
                if search.shape[0] < h or search.shape[1] < w:
                    continue
            else:
                x0, y0, search = 0, top, coarse[top:]
            scores = self._scores(search, t)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > best:
                best = score
                guess = np.float32([[t.shape[1]*2/self.w, 0, 2*(x+x0)], [0, t.shape[0]*2/self.h, 2*(y+y0)]])
                if score > .88:
                    break
        return guess

    def _scores(self, image, template):
        mask = self.support.get(template.shape)
        scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        if mask is not None:
            # A flat ice patch can have zero variance under the mask.
            scores[~np.isfinite(scores)] = 0
        return scores

    def _align(self, gray, guess):
        # Solve in the reference coordinate system. This keeps the flow window
        # small even when the full camera image is HD.
        tile = cv2.warpAffine(gray, guess, self.size, flags=_INV, borderValue=float(self.white))
        dest, status, error = cv2.calcOpticalFlowPyrLK(
            self.gray, tile, self.pts, None, winSize=(9, 9), maxLevel=1,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 10, .03))
        keep = (status.ravel() == 1) & (error.ravel() < 25)
        if keep.sum() < 5:
            return None
        # Closely spaced collinear corners cannot constrain arbitrary shear.
        # Once a diagonal wordmark has locked, solve for scale, rotation
        # and translation of that reference instead. A skater covering its
        # last letters no longer sends the rest of the mask off the print.
        rigid = self.cool_ink or (self.faint_diagonal and self.w >= 4.5 * self.h)
        fit = cv2.estimateAffinePartial2D if rigid and self.age else cv2.estimateAffine2D
        m, valid = fit(self.pts[keep], dest[keep], ransacReprojThreshold=1.25, maxIters=80)
        if m is None:
            return None
        mat = (guess[:, :2] @ m).astype(np.float32)
        mat[:, 2] += guess[:, 2]
        a, b, c, d = mat[:, :2].ravel()
        if not (.64 < a < 1.43 and .59 < d < 1.55 and abs(b) < .58 and abs(c) < .24):
            return None
        # When an ad leaves the picture, only score ink that is still visible.
        # Off-camera pixels are neither evidence of a match nor a mismatch.
        check = cv2.warpAffine(gray, mat, self.size, flags=_INV)
        delta = cv2.absdiff(check, self.gray)
        errors = delta[self.ink]
        fraction = 1.
        if self.age:
            # Use coordinates, not brightness, so a black jersey still counts
            # as an obstruction when black padding is outside the picture.
            h, w = gray.shape
            corners = self.corners @ mat[:, :2].T + mat[:, 2]
            if corners.min() < 0 or corners[:, 0].max() >= w or corners[:, 1].max() >= h:
                x, y = cv2.transform(self.ink_xy, mat)[:, 0].T
                visible = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
                fraction = float(np.mean(visible))
                # A few remaining points can fit the visible tip yet cause
                # large shear elsewhere. Retry a verified rigid shift.
                if fraction < .40 and np.abs(cv2.transform(self.corners[None], mat - guess)).max() > 6:
                    return None
                if fraction < .26:
                    return None
                errors = errors[visible]
        if valid.sum() < max(5, len(self.pts) * .26 * fraction):
            return None
        agreement = np.mean(errors < 32)
        if agreement < (.49 if self.age else .70):
            return None
        if not self.age:
            self.confidence = agreement
        return mat

    def _edge_lock(self, gray, guess):
        """Recover a clipped lock using only fresh visible strokes and a tight shift."""
        h, w = gray.shape
        corners = self.corners @ guess[:, :2].T + guess[:, 2]
        lo = np.floor(corners.min(0)).astype(int)
        hi = np.ceil(corners.max(0)).astype(int)
        if lo[1] < 0 or hi[1] > h or (lo[0] >= 0 and hi[0] <= w):
            return None
        x, r = max(0, lo[0]), min(w, hi[0])
        if r - x < 12 or r - x < .085 * (hi[0] - lo[0]):
            return None
        y, b = lo[1], hi[1]
        if b - y < 8:
            return None
        local = guess.copy()
        local[:, 2] -= x, y
        size = (r - x, b - y)
        reference = cv2.warpAffine(self.gray, local, size, borderValue=float(self.white))
        support = cv2.warpAffine(self.region, local, size)
        # Every candidate translation must score the same visible strokes.
        left, top = max(0, x - 4), max(0, y - 4)
        area = gray[top:b+4, left:r+4]
        offset = 4 if x == 0 else 0
        columns = slice(4, None) if x == 0 else slice(None, -4)
        template = reference[:, columns]
        mask = support[:, columns]
        ink = (template < self.white - 22) & (mask > 100)
        if ink.sum() < 24:
            return None
        scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        scores[~np.isfinite(scores)] = 0
        _, best, _, (dx, dy) = cv2.minMaxLoc(scores)
        if best < .61:
            return None
        match = area[dy:dy+b-y, dx:dx+template.shape[1]]
        if np.mean(cv2.absdiff(template, match)[ink] < 32) < .68:
            return None
        mat = guess.copy()
        mat[:, 2] += dx + left - x - offset, dy + top - y
        return mat

    def _locate(self, gray, coarse, mini, top):
        # Thin lettering around the centre crest and diagonal end-zone text
        # may collapse into noise on the smallest grid. Try the reference
        # scale directly. A peak only suggests a position. Full-resolution
        # flow, the affine bounds and the same initial ink agreement still
        # have to confirm it before any patch can be produced.
        if self.support and (self.arc or self.neutral):
            trials = self.search_templates[:2 if self.arc else 1]
            for template, _ in trials:
                h, w = template.shape
                if len(coarse) - top < h or coarse.shape[1] < w:
                    continue
                scores = self._scores(coarse[top:], template)
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < (.31 if self.arc else .38):
                    continue
                guess = np.float32([[w * 2 / self.w, 0, 2 * x],
                                    [0, h * 2 / self.h, 2 * (y + top)]])
                mat = self._align(gray, guess)
                if mat is not None:
                    return mat
        guess = self._find(coarse, mini, top)
        if guess is not None:
            mat = self._align(gray, guess)
            if mat is not None:
                return mat
        if self.entry_side:
            # An end-zone logo entering through the picture edge may never
            # be entirely visible. Look for the inside two thirds in a narrow
            # strip, then verify the full reference with normal ink and flow
            # requirements. Offscreen ink still counts against acquisition.
            for template, _ in self.search_templates:
                h, w = template.shape
                skip = w // 3
                left = 0 if self.entry_side < 0 else max(0, coarse.shape[1] - w - 6)
                region = coarse[top:, left:left+w+6]
                keep = slice(skip, w) if self.entry_side < 0 else slice(0, w-skip)
                mask = self.support[template.shape][:, keep].copy()
                if region.shape[0] < h or region.shape[1] < w-skip:
                    continue
                scores = cv2.matchTemplate(region, template[:, keep], cv2.TM_CCOEFF_NORMED, mask=mask)
                scores[~np.isfinite(scores)] = 0
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < .52:
                    continue
                guess = np.float32([[w * 2 / self.w, 0, 2 * (x + left - keep.start)],
                                    [0, h * 2 / self.h, 2 * (y + top)]])
                mat = self._align(gray, guess)
                if mat is not None:
                    return mat
        return None

    def _follow_tint(self, small, guess):
        # An occluding player can deprive the flow solver of usable corners.
        # Only refine translation of an established lock within a few pixels,
        # using a fresh match to the approved ink rather than old frame data.
        offset = guess.copy()
        offset[:, 2] -= guess[:, :2] @ np.float32([6, 6])
        tile = cv2.warpAffine(small, offset, (self.w + 12, self.h + 12), flags=_INV)
        blue, green, red = cv2.split(tile)
        if self.red_ink or self.red_script:
            colour = cv2.inRange(tile, (75, 68, 150), (195, 180, 248))
            tint = cv2.compare(cv2.subtract(red, cv2.max(blue, green)), 30, cv2.CMP_GT)
        else:
            colour = cv2.inRange(tile, (129, 111, 110), (202, 184, 184))
            tint = cv2.compare(cv2.subtract(blue, cv2.max(green, red)), 8, cv2.CMP_GT)
        scores = cv2.matchTemplate(colour & tint, self.ink.astype(np.uint8), cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < .39:
            return None
        offset[:, 2] += guess[:, :2] @ np.float32([x, y])
        return offset

    def track(self, gray, coarse, mini, top, search, small=None):
        if self.matrix is None:
            if not search:
                return None
            mat = self._locate(gray, coarse, mini, top)
            if mat is None:
                return None
        else:
            guess = self.matrix.copy()
            guess[:, 2] += self.velocity
            mat = self._align(gray, guess)
            if mat is None and self.age >= 8:
                mat = self._edge_lock(gray, guess)
            if mat is None and (self.entry_side or self.red_script) and self.age >= 8 and small is not None:
                mat = self._follow_tint(small, guess)
        if mat is None:
            self.misses += 1
            if self.misses > 3 or self.matrix is None:
                self.reset()
                return None
            self.matrix = guess
            # A spotlight can wash out part of a stationary sponsor. Require
            # agreement with the remaining ink before trusting the prediction.
            check = cv2.warpAffine(gray, guess, self.size, flags=_INV)
            ink = check[self.ink]
            # As keypoints slide offscreen, allow at most three predictions
            # only if the remaining print verifies the projected movement.
            if self.age >= 8:
                x, y = cv2.transform(self.ink_xy, guess)[:, 0].T
                visible = (x >= 0) & (x < gray.shape[1] - 1) & (y >= 0) & (y < len(gray) - 1)
                if .24 < np.mean(visible) < .8 and np.count_nonzero(visible) >= 42:
                    agrees = (cv2.absdiff(check, self.gray)[self.ink] < 32) & (ink < self.white - 18)
                    if np.mean(agrees[visible]) > .56:
                        return guess
            if (self.age >= 8 and np.mean(ink > 225) > .18 and np.max(np.abs(self.velocity)) < 2
                    and np.mean(cv2.absdiff(check, self.gray)[self.ink] < 34) > .16):
                return guess
            return None
        if self.matrix is not None:
            self.velocity = .2 * self.velocity + .8 * (mat[:, 2] - self.matrix[:, 2])
        self.matrix = mat
        self.misses = 0
        self.age += 1
        return mat

    def patch(self, small, mat, g, scale, boxes):
        pts = self.corners @ mat[:, :2].T + mat[:, 2]
        lo = np.floor(pts.min(axis=0)).astype(int)
        hi = np.ceil(pts.max(axis=0)).astype(int)
        left, t = max(0, int(lo[0])), max(0, int(lo[1]))
        r, b = min(small.shape[1], int(hi[0])), min(small.shape[0], int(hi[1]))
        visible = ((r - left) * (b - t)) / max(1, int((hi[0]-lo[0]) * (hi[1]-lo[1])))
        side = (self.exporting and lo[1] >= 0 and hi[1] <= len(small) and self.age >= 2
                and (lo[0] < 0 or hi[0] > small.shape[1]))
        if r <= left or b <= t or visible <= (.095 if side else .30):
            return None
        if self.oval:
            left = max(0, left - 18)
        x0, y0, x1, y1 = (round(v * scale) for v in (left, t, r, b))
        start, end = max(0, x0 - g.x0), min(g.width, x1 - g.x0)
        if start >= end or y1 <= g.kick_bottom[start:end].min() + 2 * scale:
            return None
        if any(x0 < xr and x1 > xl and y0 < yb and y1 > yt for xl, yt, xr, yb in boxes):
            return None
        local = mat.copy()
        local[:, 2] -= (left, t)
        size = (r-left, b-t)
        candidate = cv2.warpAffine(self.region, local, size)
        sample = small[t:b, left:r]
        gray = _gray(sample)
        surround = (candidate == 0) & (gray > self.white - 20) & (gray < self.white + 23)
        if y0 <= g.kick_bottom[start:end].max() + 2 * scale:
            # A rectangular crop may cross a sloping rail even though the
            # actual print is entirely on ice. Only consider verified ice.
            on_ice = _ice_side(g, scale, left, t, candidate.shape)
            if self.red_ink and self.entry_side and (x0 < g.x0 or x1 > g.x1):
                # A skater can shorten the measured kickplate by a few
                # columns. Keep only confirmed red strokes surrounded by
                # bright ice safely below the extrapolated edge. Requiring
                # local support avoids revealing a vertical slice of a
                # diagonal wordmark when the visible rail length changes.
                px = left + np.arange(candidate.shape[1]) + .5
                dist = np.maximum(g.x0 / scale - px, px - g.x1 / scale)
                height = np.where(px < g.x0 / scale, g.kick_bottom[0], g.kick_bottom[-1]) / scale
                clear = np.arange(t, b)[:, None] > height + 7 + .55 * dist
                red = cv2.inRange(sample, (75, 68, 154), (195, 180, 248))
                blue, green, channel = cv2.split(sample)
                stroke = cv2.subtract(channel, cv2.max(blue, green)) > 29
                support = cv2.blur(surround.view(np.uint8) * 255, (41, 41)) > 24
                verified = (red > 0) & stroke & (candidate > 0) & support
                adjacent = cv2.dilate(verified.view(np.uint8), _KERNEL, iterations=2)
                on_ice |= clear & (dist > 0) & (dist < 54) & ((adjacent > 0) | surround)
            surround &= on_ice
            candidate[~on_ice] = 0
            if cv2.countNonZero(candidate) < 32:
                return None
        if surround.sum() < .17 * candidate.size:
            return None
        colour = np.array(cv2.mean(sample, mask=surround.astype(np.uint8))[:3])
        if np.ptp(colour) > 26:
            return None
        self.shade = colour if self.shade is None else .73 * self.shade + .27 * colour
        # Provide a lower bound for each channel of a printed pixel. A dark
        # puck or foreign colour will be protected again at display resolution.
        ref = cv2.warpAffine(self.image, local, size, borderValue=tuple(self.shade))
        # Faint ink has no deep shadows. Give motion-blurred blades and
        # skates extra protection while allowing for subpixel resampling.
        low = cv2.erode(ref, _KERNEL, iterations=2)
        if self.violet_arc:
            # Give the violet ink one extra pixel of tolerance for the
            # oblique camera view, retaining the usual floor on other hues.
            blue, green, red = cv2.split(sample)
            tint = cv2.compare(cv2.subtract(blue, green), 9, cv2.CMP_GT)
            tint[red <= green] = 0
            cv2.copyTo(cv2.erode(low, _KERNEL), tint, low)
        limit = cv2.subtract(low, (58, 58, 58, 0))
        if self.charcoal:
            # Keep the usual dark floor away from reference-confirmed
            # strokes. Even on a stroke retain all pixels below 70 in any
            # channel or materially darker than the reference. The native
            # puck/shaft dilation and jersey guard still apply.
            near = cv2.inRange(low, (70, 70, 70), (114, 114, 114))
            np.maximum(limit, 83, out=limit)
            stroke = cv2.subtract(low, (20, 20, 20, 0))
            np.maximum(stroke, 70, out=stroke)
            cv2.copyTo(stroke, near, limit)
        elif self.faint:
            np.maximum(limit, 105, out=limit)
        elif self.cool_ink:
            np.maximum(limit, 91, out=limit)
        alpha = cv2.GaussianBlur(candidate, (5, 5), .85)
        posts = None
        if b > len(small) * .48 and not self.arc:
            posts = _glass_posts(small, left, t, alpha.shape)
            if self.blue_ink and cv2.countNonZero(posts):
                # Only restore confirmed pale blue ink in the projected
                # print. A real post, skate or neutral shaft stays protected.
                blue, green, red = cv2.split(sample)
                tint = cv2.subtract(blue, red)
                expected = cv2.subtract(ref[:, :, 0], ref[:, :, 2])
                aligned = cv2.dilate(cv2.compare(expected, 21, cv2.CMP_GT), _KERNEL)
                colour = cv2.inRange(sample, (169, 140, 112), (236, 213, 193))
                faithful = (cv2.subtract(blue, green) > 8) & (cv2.subtract(green, red) > 5)
                stroke = cv2.convertScaleAbs(cv2.subtract(tint, 19), alpha=19)
                stroke &= aligned & colour & candidate
                stroke[~faithful] = 0
                posts = cv2.subtract(posts, stroke)
            if self.glass_panel and len(gray) >= 4:
                # The glass rim terminates a short upright just below the print.
                # Require a matching panel colour and bright ice immediately above
                # the print to reject only the false continuation of that post.
                y = np.maximum(0, np.argmax(candidate, axis=0) - 5)
                strip = gray[y[None] + np.arange(4)[:, None], np.arange(gray.shape[1])]
                faithful = cv2.inRange(cv2.absdiff(ref, sample), (0, 0, 0), (50, 50, 50))
                clear = (np.min(strip, axis=0) > 180)
                posts[clear[None] & (faithful > 0) & (candidate > 0)] = 0
            cv2.subtract(alpha, posts, dst=alpha)
        if self.neutral:
            # Keep tinted goal lines and the blue crease around monochrome lettering.
            colour = cv2.compare(np.ptp(sample, axis=2), 17, cv2.CMP_GT)
            if self.faint_diagonal:
                # Allow pale green lettering along the neutral arc without
                # admitting dark jerseys, the crest or blue and red lines.
                b0, g0, r0 = cv2.split(sample)
                green = (g0 >= b0) & (g0 >= r0) & (cv2.min(b0, r0) > 140) & (cv2.subtract(g0, cv2.min(b0, r0)) < 28)
                colour[green] = 0
            cv2.subtract(alpha, cv2.dilate(colour, _KERNEL), dst=alpha)
        # A white jersey can be brighter than dark ink. Detect contiguous
        # colour changes in either direction and protect their surroundings.
        darker = cv2.subtract(cv2.erode(ref, _KERNEL), sample)
        lighter = cv2.subtract(sample, cv2.dilate(ref, _KERNEL))
        match = cv2.inRange(cv2.max(darker, lighter), (0, 0, 0), (43, 43, 43))
        if posts is not None:
            # The protected post has its own narrow guard. A second, jersey-
            # sized exclusion would leave flickering fragments at its sides.
            cv2.bitwise_or(match, posts, dst=match)
        if self.arc:
            # The crest is external to the approved print. Its dark edge
            # must not trip the jersey guard over the surrounding letters.
            # Keep the crest and blue rink markings out of the matte.
            match[candidate == 0] = 255
            blue = cv2.compare(cv2.subtract(sample[:, :, 0], sample[:, :, 2]), 12, cv2.CMP_GT)
            if self.violet_arc:
                # The approved violet lettering has more red than green.
                # Retain bluer cyan marks and protect the centre circle.
                blue[cv2.subtract(sample[:, :, 1], sample[:, :, 2]) < 4] = 0
            alpha = cv2.subtract(alpha, cv2.dilate(blue, _KERNEL))
            if self.neutral:
                # The thin grey rim beside a gold team crest can have the
                # same colour as the lettering. Reserve the rim as well.
                b0, g0, r0 = cv2.split(sample)
                gold = (r0 > 185) & (cv2.subtract(r0, b0) > 25) & (cv2.subtract(r0, g0) > 6)
                if np.count_nonzero(gold) >= 96:
                    rim = cv2.dilate(gold.view(np.uint8), _KERNEL, iterations=3)
                    alpha[rim != 0] = 0
        spotlight = None
        if self.age >= 8 and posts is None and np.max(np.abs(self.velocity)) < 2:
            # The white core of a moving spotlight already has its own
            # exclusion below. Don't expand it into a temporary jersey-sized
            # hole in stationary ink. Keep all darker and foreign-colour edges.
            white = cv2.inRange(sample, (238, 238, 238), (255, 255, 255))
            if (cv2.countNonZero(white) >= 42 and cv2.countNonZero(white & ~candidate) >= 8
                    and cv2.countNonZero(cv2.inRange(sample, (245, 245, 245), (255, 255, 255))) >= 30
                    and not cv2.countNonZero(cv2.inRange(sample, (0, 0, 0), (74, 74, 74)))):
                spotlight = cv2.inRange(sample, (244, 244, 244), (255, 255, 255))
                bright_area = cv2.dilate(white, np.ones((11, 11), np.uint8))
                lifted = cv2.inRange(darker, (0, 0, 0), (16, 16, 16))
                dark_detail = cv2.inRange(sample, (0, 0, 0), (105, 105, 105))
                match |= bright_area & lifted & ~cv2.dilate(dark_detail, _KERNEL)
        body = cv2.compare(cv2.blur(match, (5, 5)), 168, cv2.CMP_LT)
        if cv2.countNonZero(body):
            guard = cv2.dilate(body, _KERNEL, iterations=4)
            alpha = cv2.subtract(alpha, cv2.GaussianBlur(guard, (5, 5), 1.))
        if self.neutral and not self.charcoal:
            # A thin, blurred shaft can be as light as the print between its
            # dark ends. Raise the native detail floor only beside a dark
            # core and where the current stroke diverges from the reference.
            delta = cv2.subtract(_gray(ref), gray)
            dark = cv2.compare(gray, 99, cv2.CMP_LT) & cv2.compare(delta, 40, cv2.CMP_GT)
            if cv2.countNonZero(dark):
                trace = cv2.compare(delta, 27, cv2.CMP_GT) & cv2.compare(gray, 132, cv2.CMP_LT)
                trace &= cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                cover = cv2.dilate(trace, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
                np.maximum(limit, cv2.min(cover, 113)[:, :, None], out=limit)
        if self.compact_blue:
            # Preserve the span between dark foreground details even when
            # the shaft itself has the same brightness as nearby lettering.
            delta = cv2.subtract(_gray(ref), gray)
            tips = cv2.compare(delta, 42, cv2.CMP_GT) & cv2.compare(gray, 128, cv2.CMP_LT)
            points = cv2.findNonZero(tips)
            if points is not None and len(points) >= 3:
                _, _, tw, th = cv2.boundingRect(points)
                if 9 <= max(tw, th) <= 40:
                    keep = np.zeros_like(tips)
                    cv2.fillConvexPoly(keep, cv2.convexHull(points), 255)
                    keep = cv2.dilate(keep, _KERNEL)
                    cv2.subtract(alpha, cv2.GaussianBlur(keep, (3, 3), .65), dst=alpha)
        if posts is not None and self.red_ink and cv2.countNonZero(posts):
            # A glass seam can pick up a red fringe from a bright sponsor.
            # Recover only saturated strokes inside its projected footprint
            # that agree with the original colour. Keep neutral posts, goal
            # lines and any darker foreground detail under the usual guards.
            fringe = cv2.dilate(posts, np.ones((1, 13), np.uint8))
            bc, gc, rc = cv2.split(sample)
            red = cv2.subtract(rc, cv2.max(bc, gc))
            strength = cv2.convertScaleAbs(cv2.subtract(red, 27), alpha=10)
            expected = cv2.inRange(ref, (76, 68, 150), (184, 175, 255))
            matched = cv2.inRange(sample, (75, 68, 154), (195, 180, 248))
            inner = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
            fringe &= cv2.dilate(expected, _KERNEL) & matched & inner
            cv2.max(alpha, cv2.bitwise_and(strength, fringe), dst=alpha)
        if self.red_ink and self.entry_side and cv2.countNonZero(body):
            # The broad jersey margin also excludes exposed red ink beside a skate.
            # Recover only source red inside aligned reference strokes. Raise the
            # display-resolution floor nearby to retain dark and green equipment.
            bc, gc, rc = cv2.split(sample)
            strength = cv2.subtract(rc, cv2.max(bc, gc))
            red = cv2.convertScaleAbs(cv2.subtract(strength, 23), alpha=12)
            expected = cv2.inRange(ref, (76, 68, 150), (184, 175, 255))
            rb, rg, rr = cv2.split(ref)
            expected &= cv2.compare(cv2.subtract(rr, cv2.max(rb, rg)), 21, cv2.CMP_GT)
            exposed = cv2.inRange(sample, (89, 78, 154), (195, 180, 248))
            exposed &= cv2.dilate(expected, _KERNEL) & candidate & cv2.dilate(guard, _KERNEL)
            addition = red & exposed
            changed = cv2.dilate(cv2.compare(addition, alpha, cv2.CMP_GT), _KERNEL)
            if cv2.countNonZero(changed):
                raised = cv2.max(limit, (84, 76, 135, 0))
                cv2.copyTo(raised, changed, limit)
                cv2.max(alpha, addition, dst=alpha)
        if self.cool_ink:
            # Remove the cool fringe beside a neutral post, including thin
            # lettering interrupted in the reference by a glass seam.
            bc, gc, rc = cv2.split(sample)
            tint = cv2.subtract(bc, cv2.max(rc, gc))
            ink = cv2.convertScaleAbs(cv2.subtract(tint, 5), alpha=26)
            valid = cv2.inRange(sample, (129, 111, 110), (202, 184, 184))
            bridge = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
            bridge &= cv2.dilate(candidate, _KERNEL, iterations=4)
            if cv2.countNonZero(body):
                bridge = cv2.subtract(bridge, guard)
            cv2.max(alpha, ink & valid & bridge, dst=alpha)
        if self.oval:
            add_oval(small, mat, left, t, alpha, limit, _ice_side(g, scale, left, t, alpha.shape))
        bright = cv2.subtract(gray, max(float(self.white) + 8, 239.))
        alpha = cv2.subtract(alpha, cv2.convertScaleAbs(bright, alpha=16))
        if spotlight is not None:
            alpha = cv2.subtract(alpha, spotlight)
        # Restrict dark-edge tolerance to stationary ink under bright moving
        # spotlights. Leave bright reflections visible.
        threshold = 106 if self.cool_ink else 70 if self.charcoal else 83
        if self.paired_type:
            # Restrict lower native tolerance to registered dark type. An
            # unaligned stick, uniform or foreground shadow restores the full
            # guard around the player, including the adjacent antialiasing.
            glyph = cv2.inRange(low, (61, 61, 61), (128, 128, 128))
            foreign = (gray < 67) | ((gray < 130) & (glyph == 0)) | (body > 0)
            blocked = cv2.dilate(foreign.view(np.uint8), _KERNEL, iterations=4)
            np.maximum(limit, 83, out=limit)
            limit[(glyph > 0) & (blocked == 0)] = 59
            threshold = 59
        if self.age >= 8 and np.max(np.abs(self.velocity)) < 2 and (bright > 8).sum() > 40:
            threshold = 70
        # Begin fading several frames earlier on fast pans. On a
        # slow reversal keep the logo hidden while it is still trackable.
        speed = abs(float(self.velocity[0])) / max(1, int(hi[0] - lo[0]))
        self.speed = .8 * self.speed + .2 * speed
        start_fade = .65 + min(.20, max(0., 5. * (self.speed - .008)))
        if not self.exporting and lo[1] >= 0 and hi[1] <= len(small) and self.age:
            # Hold a stable side crop longer. Keep enough room for a
            # gradual release if a quick pan loses the final points.
            start_fade = .65 + min(.07, max(0., 2. * (self.speed - .008)))
        if side and visible < start_fade:
            # A crop of the bounding box needn't imply a lost track. Keep
            # authenticated ink hidden through the last edge of the picture.
            expected = _gray(ref)
            detail = (candidate > 96) & (expected < self.white - 22)
            if detail.sum() >= 30:
                agree = np.mean(cv2.absdiff(expected, gray)[detail] < 34)
                if agree >= .60:
                    start_fade = 0.
        if visible < start_fade:
            weight = 1. - (start_fade - visible) / .38
            if weight < .03:
                return None
            cv2.convertScaleAbs(alpha, dst=alpha, alpha=weight)
        shade = self.shade
        if self.entry_side or self.charcoal or self.glass_panel:
            # Above and below the glass rim the same white ice typically
            # differs by 10-20 levels. Estimate the local illumination from
            # the unpainted ice around each stroke. Sparse neighbourhoods
            # revert smoothly to the temporally filtered rink colour.
            bs, gs, rs = cv2.split(sample)
            spread = cv2.subtract(cv2.max(bs, cv2.max(gs, rs)), cv2.min(bs, cv2.min(gs, rs)))
            good = (candidate == 0) & (spread <= 16) & (gray > self.white - 16) & (gray < 243)
            if y0 <= g.kick_bottom[start:end].max() + 2 * scale:
                good &= on_ice
            weight = good.astype(np.float32)
            delta = cv2.subtract(sample.astype(np.float32), tuple(self.shade))
            delta[~good] = 0
            support = cv2.blur(weight, (31, 27))
            light = cv2.blur(delta, (31, 27)) / np.maximum(.07, support[:, :, None])
            shade = self.shade.astype(np.float32) + cv2.blur(np.clip(light, -22, 22), (9, 9))
        return (x0, y0, x1, y1), limit, alpha, threshold, shade


class IceCleaner:
    def __init__(self, images):
        self.targets = [_Sponsor(image) for image in images]
        if not self.targets:
            raise ValueError("Empty ice profile")
        self.reset()

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as samples:
            cleaner = cls([samples[k] for k in samples.files])
            # This offset is defined only for a manually reviewed crop.
            # Untagged lettering and automatically discovered samples never
            # authorize edits outside the sampled rectangle.
            for key, target in zip(samples.files, cleaner.targets, strict=True):
                target.glass_panel = (key.endswith("_glass_panel") and target.size == (141, 48)
                                      and bool(target.support) and not target.neutral)
                target.violet_arc = key.endswith("_violet_arc") and target.arc
                target.red_script = (key.endswith("_red_script") and target.size == (111, 36)
                                     and bool(target.support) and not target.neutral)
                target.oval = key.endswith("_green_oval") and target.size == (62, 30) and target.neutral
            return cleaner

    def reset(self):
        for target in self.targets:
            target.reset()
        self.index = 0
        self.matches = []

    def _measure(self, small, gray, coarse, mini, top, g, scale, boxes):
        """Search independent references concurrently. Preserve profile order for overlap ties."""
        def scheduled(n):
            return self.index == 0 or (self.index + n) % 4 == 0

        def measure(n):
            target = self.targets[n]
            if target.near:
                patch = near_patch(target, small, g, scale, boxes)
                if target.near == "oval":
                    # The centre band has the same colour as a blurred
                    # shaft. Avoid reacquiring it on a fast pan through
                    # the moving uprights, even with a strong colour match.
                    edges = target.near_edges
                    if patch is None:
                        edges.clear()
                    else:
                        left, _, right, _ = patch[0]
                        if not edges:
                            target.entering = left <= 1 or right >= round(640 * scale) - 1
                        edges.append((left / scale, right / scale))
                        # Recorded playback can reject fleeting red marks
                        # using later observations before emitting a frame.
                        if target.entering and not target.fade and not target.exporting:
                            if len(edges) < edges.maxlen or np.ptp(edges, axis=0).max() > 12:
                                return None
                return patch
            mat = target.track(gray, coarse, mini, top, scheduled(n), small)
            return target.patch(small, mat, g, scale, boxes) if mat is not None else None

        indices = range(len(self.targets))
        if len(indices) < 5:
            return [measure(i) for i in indices]
        # A masked, full-ice correlation is more expensive than following an
        # existing lock. Give it a head start while the caller handles the rest.
        pending = [i for i in indices if scheduled(i) and not self.targets[i].near and self.targets[i].matrix is None]
        pending.sort(key=lambda i: bool(self.targets[i].support), reverse=True)
        jobs = {}
        try:
            for i in pending[:2]:
                jobs[i] = _SEARCH_POOL.submit(measure, i)
            hits = [None if i in jobs else measure(i) for i in indices]
            for i, future in jobs.items():
                hits[i] = future.result()
            return hits
        except BaseException:
            # A failed task must not leave a worker mutating a target while
            # the caller resets its tracker or advances to another picture.
            wait(jobs.values())
            raise

    def update(self, small: np.ndarray, g: BoardGeometry, width: int, boxes=(), *, exporting=False):
        if small.shape[1] != WIDTH:
            small = cv2.resize(small, (WIDTH, round(small.shape[0] * WIDTH / small.shape[1])))
        scale = width / WIDTH
        if len(small) < 8:
            self.reset()
            return []
        gray = _gray(small)
        coarse = cv2.resize(gray, (WIDTH // 2, max(1, len(gray) // 2)), interpolation=cv2.INTER_AREA)
        np.maximum(coarse, 138, out=coarse)
        mini = cv2.resize(coarse, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        top = max(0, int(g.kick_bottom.min() / (scale * 2)))
        patches = []
        ranks = []
        self.matches = []
        for target in self.targets:
            target.exporting = exporting
        hits = self._measure(small, gray, coarse, mini, top, g, scale, boxes)
        for target, patch in zip(self.targets, hits, strict=True):
            if patch is None:
                target.fade = 0
                continue
            # Recover gently after a tracking gap or occluding graphic too.
            target.fade = 8 if not self.index else min(8, target.fade + 1)
            if target.fade < 8:
                # File export needs the original current-frame matte when a
                # later observation can verify an earlier acquisition.
                raw = patch[2]
                patch = (*patch[:2], cv2.convertScaleAbs(raw, alpha=target.fade / 8.), *patch[3:])
            else:
                raw = patch[2]
            # A second reference can lock onto an already cleaned print.
            # Keep the established matte until its challenger has faded in,
            # then prefer the strongest lock. Never paint an occlusion twice.
            score = (target.fade, target.confidence)
            x0, y0, x1, y1 = patch[0]
            area = (x1 - x0) * (y1 - y0)
            for j, other in enumerate(patches):
                u0, v0, u1, v1 = other[0]
                overlap = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
                if overlap > .6 * min(area, (u1 - u0) * (v1 - v0)):
                    if score > ranks[j]:
                        patches[j], ranks[j] = patch, score
                        self.matches[j] = (target, raw)
                    break
            else:
                patches.append(patch)
                ranks.append(score)
                self.matches.append((target, raw))
        self.index += 1
        return patches


def paint_ice(frame, patches, *, rgb=False):
    """Protect small foreground details at native resolution, including on CUDA."""
    for (x0, y0, x1, y1), limit, mask, threshold, shade in patches:
        dst = frame[y0:y1, x0:x1]
        size = (dst.shape[1], dst.shape[0])
        floor = cv2.resize(limit, size)
        alpha = cv2.resize(mask, size)
        spatial = shade.ndim == 3
        if spatial:
            shade = cv2.resize(shade, size)
        if rgb:
            import torch
            import torch.nn.functional as F  # noqa: N812

            bound = torch.as_tensor(floor[:, :, ::-1].copy(), device=dst.device)
            a = torch.as_tensor(alpha, device=dst.device).float() / 255
            ice = torch.as_tensor(shade[..., ::-1].copy(), device=dst.device, dtype=torch.float32)
            keep = ((dst < bound).any(-1) | (dst.amax(-1) < threshold)).float()
            keep = F.max_pool2d(keep[None, None], 5, 1, 2)[0, 0]
            dst.copy_((torch.lerp(dst.float(), ice, (a * (1 - keep))[..., None]) + .5).to(torch.uint8))
        else:
            # Compare all three channels without building H x W x 3 boolean arrays.
            above = cv2.inRange(cv2.subtract(floor, dst), (0, 0, 0), (0, 0, 0))
            dark = cv2.inRange(dst, (0, 0, 0), (threshold - 1,) * 3)
            valid = cv2.erode(cv2.subtract(above, dark), _KERNEL, iterations=2)
            cv2.bitwise_and(alpha, valid, dst=alpha)
            a = cv2.merge([alpha] * 3).astype(np.float32) * (1. / 255.)
            src = dst.astype(np.float32)
            diff = cv2.subtract(shade if spatial else tuple(map(float, shade)), src)
            cv2.convertScaleAbs(cv2.add(src, cv2.multiply(a, diff)), dst=dst)
