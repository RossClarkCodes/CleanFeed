"""Detect static broadcast score graphics that can overlap the board face.

Detection uses a normalized thumbnail. A graphic needs sharp light type on
dark fields in both rows, a horizontal rule and detail fixed to the screen.
No template of a particular team, network or advertisement is required.
"""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def _is_graphic(gray: np.ndarray, text: np.ndarray, stable: np.ndarray, lines: np.ndarray,
                left: int, right: int) -> bool:
    # Skip most windows before examining their horizontal and temporal structure.
    core = np.s_[20:44, left:right]
    if cv2.mean(text[core])[0] < .058:
        return False
    if cv2.mean(stable[core])[0] < .81 or cv2.mean(text[20:31, left:right])[0] < .027:
        return False
    if cv2.mean(text[32:44, left:right])[0] < .032:
        return False
    # Glass panels and the white boards often have dark lettering in one row.
    if (gray[core] < 70).mean() < .22 or (gray[core] > 150).mean() < .074:
        return False
    # Taller two-row clocks can have a translucent top and a single sharp
    # bottom edge at y=55. Missing that border makes protection intermittent.
    line = lines[10:54, left:right].sum(axis=1).max()
    if cv2.mean(text[48:56, left:right])[0] > .028 and cv2.mean(stable[45:55, left:right])[0] > .82:
        line = max(line, lines[54:58, left:right].sum(axis=1).max())
    return bool(line > .42 * (right - left))


def _side_extent(text: np.ndarray, stable: np.ndarray, lines: np.ndarray) -> Box:
    # Expand a compact two-row graphic only where a stationary word or
    # horizontal border continues. This avoids following a passing stanchion.
    outer = np.s_[20:45, 152:184]
    wide = ((cv2.mean(text[outer])[0] > .036 and cv2.mean(stable[outer])[0] > .87)
            or (lines[32:58, 123:183].sum(axis=1).max() > 48 and cv2.mean(stable[outer])[0] > .79))
    x0 = 12 if wide or cv2.mean(text[20:47, 15:30])[0] > .035 else 29
    # Keep discrete panel sizes. Following individual glyphs causes jitter
    # when a clock digit changes or a word passes behind the panel edge.
    x1 = 195 if wide else (157 if x0 == 12 else 150)
    y1 = 52
    if cv2.mean(text[48:56, 28:142])[0] > .028:
        y1 = 60
    if cv2.mean(text[61:65, 28:142])[0] > .032 and lines[59:67, 28:142].sum(axis=1).max() > 40:
        y1 = 67
    # On a wide clock, two stationary horizontal rules can enclose a
    # short shots-on-goal row. Passing print underneath can otherwise
    # stretch the protection box by up to fifteen thumbnail rows. Do not
    # trim a genuine extension with its own strong, stable bottom rule.
    if wide and y1 > 52:
        rows = lines[:, 42:183].sum(1)
        double = rows[40:44].max() > 90 and rows[48:51].max() > 88
        extension = rows[58:68].max() > 88 and cv2.mean(stable[54:62, 42:183])[0] > .92
        if double and cv2.mean(stable[40:49, 42:183])[0] > .91 and not extension:
            y1 = 52
    # A long, attached programme banner can be mistaken for another clock.
    if wide and lines[40:50, 155:338].sum(axis=1).max() > 135 and cv2.mean(stable[20:44, 210:338])[0] > .90:
        x1 = 354
    return x0, 9, x1, y1


class ScorebugTracker:
    """Return half-open protection rectangles in full-resolution coordinates."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._previous = None
        self._anchor = None
        self._boxes = []

    def _confirmed(self, current):
        """Keep a previously recognized score graphic only while its actual glyph edges match.

        The board can move behind a translucent score strip, disturbing its dark-area
        estimate. Compare to the last *positive* detection, never to an inferred box.
        A change of scene or removal of the score strip must release it immediately.
        """
        if self._anchor is None:
            return []
        held = []
        for x0, y0, x1, y1 in self._boxes:
            region = np.s_[20:44, x0:x1]
            old = self._anchor[region]
            shape = cv2.morphologyEx(old, cv2.MORPH_GRADIENT, None)
            edges = shape > 82
            n = np.count_nonzero(edges)
            if n < 120:
                continue
            changed = cv2.absdiff(current[region], old)
            if np.count_nonzero((changed < 22) & edges) > .78 * n:
                held.append((x0, y0, x1, y1))
        return held

    def update(self, small: np.ndarray, full_size: tuple[int, int], cut: bool) -> list[Box]:
        h = small.shape[0]
        top = cv2.cvtColor(small[:max(1, round(.2 * h))], cv2.COLOR_BGR2GRAY)
        if top.shape != (72, 640):
            top = cv2.resize(top, (640, 72), interpolation=cv2.INTER_LINEAR)
        previous, self._previous = self._previous, top
        if cut or previous is None:
            self._anchor = None
            self._boxes = []
            return []

        stable = (cv2.absdiff(top, previous) < 15).astype(np.uint8)
        text = ((top > 138) & (cv2.erode(top, None) < 75)).astype(np.uint8) & stable
        lines = cv2.absdiff(top[:-1], top[1:]) > 22
        boxes = []
        if _is_graphic(top, text, stable, lines, 28, 142):
            extent = _side_extent(text, stable, lines)
            if extent[2] == 195 and extent[3] == 67:
                # A moving board under a white clock can imitate an extra
                # row. Require its own fixed content below the clock's
                # bright bottom rule before covering that part of the wall.
                row = slice(28, 164)
                if ((top[57, row] > 178).mean() > .85 and (top[58, row] < 111).mean() > .85
                        and stable[57:59, row].mean() > .92 and stable[60:66, row].mean() < .98):
                    extent = (*extent[:3], 60)
            if small.shape[:2] == (360, 640):
                # A saturated team-colour strip can carry small type at
                # nearly the same luma as the background. Require stable
                # colour across the full width directly below the clock.
                b, g, r = cv2.split(small[51:68, 28:142])
                stripe = cv2.subtract(r, cv2.max(g, b)) > 80
                if (stripe & (stable[51:68, 28:142] > 0)).mean() > .68:
                    extent = (*extent[:3], 70)
            boxes.append(extent)
        if _is_graphic(top, text, stable, lines, 498, 612):
            left, y0, right, y1 = _side_extent(text[:, ::-1], stable[:, ::-1], lines[:, ::-1])
            boxes.append((640 - right, y0, 640 - left, y1))
        if not boxes and _is_graphic(top, text, stable, lines, 248, 392):
            # Some graphics slide a second panel out on either side of the clock.
            # Require both wings to share a horizontal border before widening.
            rule = lines[41:49]
            long = ((rule[:, 130:210].sum(1) > 31) & (rule[:, 430:510].sum(1) > 31)).any()
            if not long:
                rule = lines[13:20]
                long = ((rule[:, 130:210].sum(1) > 40) & (rule[:, 430:510].sum(1) > 40)).any()
            margin = 96 if long else 220
            # A single-row ribbon can extend well beyond the team names.
            # Require a shared continuous lower border across both wings,
            # and stationary content in both before increasing the width.
            stripe = lines[35:42, 158:495].sum(1).max() > 290
            if stripe and min(cv2.mean(stable[19:39, x:x + 56])[0] for x in (159, 432)) > .82:
                boxes.append((153, 12, 498, 43))
            else:
                boxes.append((margin, 9, 640 - margin, 51))
        if boxes:
            self._boxes, self._anchor = boxes, top
        else:
            boxes = self._confirmed(top)
            if not boxes:
                self._boxes, self._anchor = [], None
        fw, fh = full_size
        return [(x0 * fw // 640, y0 * fh // 360, (x1 * fw + 639) // 640, (y1 * fh + 359) // 360)
                for x0, y0, x1, y1 in boxes]

