"""Zero-latency shot-cut detection and global motion between consecutive frames.

Cuts: HSV colour-histogram (Bhattacharyya) distance on a thumbnail, which needs no future frames.
Motion: phase correlation of thumbnails gives a global translation good enough to carry geometry
and the board colour model from one frame to the next under pans.
Dissolves: one picture fades into another without a jump in colour. What motion does not explain
then changes in the same direction, all over the picture, for several frames.
"""

from __future__ import annotations

import cv2
import numpy as np

THUMB = (160, 90)
# Share of the picture that keeps changing the same way by at least STEP grey levels, and the
# correlation of two successive changes. On 6,900 labelled frames of the development game these
# limits catch 92% of dissolve frames and 5 of the 6,717 others. Shots that look alike are missed.
STEP, MIXED, ALIKE = .8, .5, .85
# Repeated or uneven source frames interrupt a dissolve for a moment.
HOLD = 2
BORDER = 5


class ShotTracker:
    def __init__(self, cut_threshold: float = 0.35):
        self.cut_threshold = cut_threshold
        self.prev_hist: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.last_distance = 0.0
        self.change: np.ndarray | None = None     # last change that motion does not explain
        self.mixing = False                       # the current frame is part of a dissolve
        self.hold = 0
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def reset(self) -> None:
        self.prev_hist = None
        self.prev_gray = None
        self.change = None
        self.mixing = False
        self.hold = 0

    def _dissolving(self, gray: np.ndarray) -> bool:
        """Compare what motion cannot explain with the same one frame earlier."""
        h, w = gray.shape
        now, before = gray.astype(np.uint8), self.prev_gray.astype(np.uint8)
        # Players and a zoom move parts of the picture differently. Appearing people do not move.
        flow = cv2.blur(self.flow.calc(now, before, None), (9, 9))
        mx = np.arange(w, dtype=np.float32) + flow[..., 0]
        my = np.arange(h, dtype=np.float32)[:, None] + flow[..., 1]
        change = cv2.blur(gray - cv2.remap(self.prev_gray, mx, my, cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE), (9, 9))
        last, self.change = self.change, change
        if last is None:
            return False
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        inside[:BORDER] = inside[-BORDER:] = inside[:, :BORDER] = inside[:, -BORDER:] = False
        if inside.mean() < .3:
            return False
        b = cv2.remap(last, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[inside]
        a = change[inside]
        if ((a * b > 0) & (np.minimum(np.abs(a), np.abs(b)) > STEP)).mean() < MIXED:
            return False
        return float(a @ b) > ALIKE * float(np.sqrt((a @ a) * (b @ b)))

    def update(self, frame: np.ndarray, full_size: tuple[int, int] | None = None
               ) -> tuple[bool, tuple[float, float], float]:
        """Returns (is_cut, (dx, dy) full-res translation from previous frame, phase response).

        ``frame`` may be a downscaled copy; pass ``full_size`` (w, h) so the shift is in full-res px.
        """
        thumb = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
        fw, fh = full_size or (frame.shape[1], frame.shape[0])
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cut, shift, resp = False, (0.0, 0.0), 0.0
        if self.prev_hist is None:
            cut = True
        else:
            d = cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            self.last_distance = float(d)
            cut = d > self.cut_threshold
            if not cut:
                win = cv2.createHanningWindow(THUMB, cv2.CV_32F)
                (sx, sy), resp = cv2.phaseCorrelate(self.prev_gray, gray, win)
                shift = (sx * fw / THUMB[0], sy * fh / THUMB[1])
                self.hold = HOLD + 1 if self._dissolving(gray) else max(0, self.hold - 1)
        if cut:
            self.change, self.hold = None, 0
        self.mixing = self.hold > 0
        self.prev_hist, self.prev_gray = hist, gray
        return cut, shift, float(resp)
