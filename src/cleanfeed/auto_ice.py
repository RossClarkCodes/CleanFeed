"""Opt-in discovery of isolated ice prints, scoped to one recording and kept in RAM."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .ice import WIDTH, IceCleaner

_MAX_PRINTS = 6
_WORDMARK = np.ones((9, 13), np.uint8)
_LETTERING = np.ones((3, 13), np.uint8)


@dataclass
class _Candidate:
    x: int
    y: int
    w: int
    h: int
    tile: np.ndarray
    signature: np.ndarray
    quality: float


def _propose(small, g, width, boxes=(), *, retry=True):
    if g is None or g.confidence < 0.56:
        return []
    scale = width / WIDTH
    if small.shape[1] != WIDTH:
        small = cv2.resize(small, (WIDTH, round(small.shape[0] * WIDTH / small.shape[1])))
    h = len(small)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lo = max(int(g.kick_bottom.min() / scale), 0)
    if lo > h - 35:
        return []
    # Estimate white ice in this shot. No brightness prior from earlier edits.
    hist = cv2.calcHist([gray[lo::2, ::2]], [0], None, [20], [180, 256]).ravel()
    white = int(182 + np.argmax(hist) * 3.8)
    if white < 195:
        return []
    ink = cv2.threshold(gray, white - 31, 255, cv2.THRESH_BINARY_INV)[1]
    ink = ink[lo:]
    ink[0] = 255
    # Prefer a whole logo. The taller kernel sometimes joins lettering to a
    # nearby faceoff dot or glass stanchion. Retry with less vertical reach,
    # keeping the same six-pixel margin and all the same safety checks.
    found = _groups(ink, _WORDMARK, small, lo, white, scale, g, boxes)
    if found or not retry:
        return found
    return _groups(ink, _LETTERING, small, lo, white, scale, g, boxes)


def _groups(ink, kernel, small, lo, white, scale, g, boxes):
    h, w = small.shape[:2]
    pad = 6 - len(kernel) // 2
    ink_group = cv2.dilate(ink, kernel)
    _, groups, stats, _ = cv2.connectedComponentsWithStats(ink_group)
    out = []
    for group, (x, y, bw, bh, _area) in enumerate(stats[1:], 1):
        x, y, bw, bh = int(x), int(y) + lo - pad, int(bw), int(bh) + 2 * pad
        if x < 3 or y < 3 or x + bw >= w - 3 or y + bh > h * 0.92 or not 55 <= bw <= 202 or not 20 <= bh <= 103:
            continue
        if not 1.08 <= bw / bh <= 6.2:
            continue
        x0, x1 = round(scale * x), round(scale * (x + bw))
        y0, y1 = round(scale * y), round(scale * (y + bh))
        left = max(0, x0 - g.x0)
        right = min(g.width, x1 - g.x0)
        if right - left < 0.72 * bw * scale or y0 <= g.kick_bottom[left:right].max() + 3 * scale:
            continue
        if any(x0 < xr and x1 > xl and y0 < yb and y1 > yt for xl, yt, xr, yb in boxes):
            continue
        tile = small[y : y + bh, x : x + bw].copy()
        ids = groups[y - lo : y + bh - lo, x : x + bw]
        # Calibration rectangles can graze a blue line or other graphic.
        # Exclude every component not connected to this wordmark.
        unrelated = (ids != group) & (ids != 0)
        if unrelated.any():
            if unrelated.mean() > 0.23 or np.mean(ids == 0) < 0.13:
                continue
            tile[unrelated] = np.mean(tile[ids == 0], axis=0)
        b = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        edge = np.hstack([b[0], b[-1], b[:, 0], b[:, -1]])
        if np.count_nonzero(edge < white - 24) > 0.015 * len(edge) or np.std(edge) > 10:
            continue
        if b.min() < 74 or np.count_nonzero(b < 103) > 0.05 * b.size:
            continue
        white0 = float(np.median(edge))
        ink0 = b < white0 - 27
        if not 0.065 < ink0.mean() < 0.47 or ink0.sum() < 180 or np.mean(b[ink0]) > white0 - 43:
            continue
        points = cv2.goodFeaturesToTrack(b, 60, 0.016, 3, blockSize=3)
        if points is None or len(points) < 10:
            continue
        if _rink_mark(tile, ink0):
            continue
        sig = cv2.resize(b, (72, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        sig -= sig.mean()
        sig /= max(cv2.norm(sig), 1)
        quality = float(len(points)) + min(50, np.std(b)) - np.std(edge)
        out.append(_Candidate(x, y, bw, bh, tile, sig, quality))
    return out


def _rink_mark(tile, ink):
    """Reject faint red line work and small red disks next to lettering."""
    b, g, r = cv2.split(tile)
    rg = cv2.subtract(r, g)
    rb = cv2.subtract(r, b)
    red = ((rg > 8) & (rb > 4)).astype(np.uint8)
    # Orange lettering also passes the red test. Require distinctly more
    # green than blue to exempt it, and still reject any nearby red disks.
    if np.mean(red[ink]) > 0.65 and np.median(rg[ink]) < 46 and np.median(cv2.subtract(g, b)[ink]) < 12:
        return True
    for x, y, w, h, a in cv2.connectedComponentsWithStats(red)[2][1:]:
        if 7 <= w <= 34 and 3 <= h <= 18 and 0.95 <= w / h <= 5 and a > 0.55 * w * h:
            if np.median(rg[y : y + h, x : x + w]) < 50:
                return True
    return False


def _similar(a, b, threshold):
    return 0.77 < a.w / b.w < 1.3 and 0.77 < a.h / b.h < 1.3 and np.sum(a.signature * b.signature) > threshold


def _distance(a, b):
    return np.hypot(a.x + a.w / 2 - b.x - b.w / 2, a.y + a.h / 2 - b.y - b.h / 2)


class AutoIce:
    """Create per recording. Shot resets clear tentative matches and preserve confirmed prints."""

    def __init__(self):
        self._window: deque[list[_Candidate]] = deque(maxlen=12)
        self._approved: list[_Candidate] = []
        self._tracker: IceCleaner | None = None
        self._index = 0
        self._visible = False

    def reset(self):
        self._window.clear()
        if self._tracker is not None:
            self._tracker.reset()
        self._index = 0
        self._visible = False

    def update(self, small, g, width, boxes=()):
        if g is None:
            self.reset()
            return []
        if self._index % 8 == 0 and len(self._approved) < _MAX_PRINTS:
            self._observe(small, g, width, boxes)
        self._index += 1
        patches = [] if self._tracker is None else self._tracker.update(small, g, width, boxes)
        self._visible = bool(patches)
        return patches

    def _observe(self, small, g, width, boxes):
        # Splitting a logo already being tracked can learn a duplicate subword.
        found = _propose(small, g, width, boxes, retry=not self._visible)
        for candidate in found:
            if len(self._approved) >= _MAX_PRINTS or any(_similar(candidate, old, 0.6) for old in self._approved):
                continue
            # Require three separate observations and motion across the screen.
            matches = []
            for frame in self._window:
                for old in frame:
                    if _similar(candidate, old, 0.81):
                        matches.append(old)
                        break
            if len(matches) < 2 or not 18 <= max(_distance(candidate, old) for old in matches) <= 400:
                continue
            ranked = sorted([candidate, *matches], key=lambda p: p.quality, reverse=True)
            for ref in ranked[:3]:
                try:
                    probe = IceCleaner([ref.tile])
                except ValueError:
                    continue
                # The regular tracker must independently find the print in the expected location.
                patches = probe.update(small, g, width, boxes)
                if not patches:
                    continue
                x, y, x1, y1 = patches[0][0]
                dx = (x + x1) * WIDTH / (2 * width) - (candidate.x + candidate.w / 2)
                dy = (y + y1) * WIDTH / (2 * width) - (candidate.y + candidate.h / 2)
                if max(abs(dx), abs(dy)) > 8:
                    continue
                self._approved.append(ref)
                probe.reset()
                if self._tracker is None:
                    # Start mid-shot on a search frame so the first print fades in.
                    self._tracker = probe
                    self._tracker.index = 4
                else:
                    self._tracker.targets.extend(probe.targets)
                break
        self._window.append(found)
