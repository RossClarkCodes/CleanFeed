"""Zero-latency shot-cut detection and global motion between consecutive frames.

Cuts: HSV colour-histogram (Bhattacharyya) distance on a thumbnail, which needs no future frames.
Motion: phase correlation of thumbnails gives a global translation good enough to carry geometry
and the board colour model from one frame to the next under pans.
"""

from __future__ import annotations

import cv2
import numpy as np

THUMB = (160, 90)


class ShotTracker:
    def __init__(self, cut_threshold: float = 0.35):
        self.cut_threshold = cut_threshold
        self.prev_hist: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.last_distance = 0.0

    def reset(self) -> None:
        self.prev_hist = None
        self.prev_gray = None

    def update(self, frame: np.ndarray) -> tuple[bool, tuple[float, float], float]:
        """Returns (is_cut, (dx, dy) full-res translation from previous frame, phase response)."""
        thumb = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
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
                sc = frame.shape[1] / THUMB[0]
                shift = (sx * sc, sy * (frame.shape[0] / THUMB[1]))
        self.prev_hist, self.prev_gray = hist, gray
        return cut, shift, float(resp)
