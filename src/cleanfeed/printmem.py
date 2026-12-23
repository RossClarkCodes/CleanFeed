"""Tell print from foreground by what stays on the boards.

A single picture cannot tell a black advertisement from a puck or dark
equipment. Print keeps its place on the board while the camera moves and a
puck does not. Remember original board pixels in board coordinates, align them
to the current picture with sub-pixel accuracy, and compare.

``same`` marks print seen here before. ``changed`` and ``smear`` mark something
in front of a known surface, whether or not the network recognises it. ``veil``
is the opacity of a faint dark smear, measured against the print behind it. The
memory never supplies pixels for the output.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# A pixel is learned only where the network is confident that it is background.
LEARN_BELOW = -3.
# Observations needed before a pixel counts as known. A shot starts at one.
TRUSTED = 3
# Share of differing pixels around a place that makes a change widespread, and
# the pictures a small isolated change has to stay before it counts as print.
SPREAD, ADOPT_SPOT = .30, 24
# Noise allowance in 8-bit levels, plus a share of the local contrast for the
# registration error that remains at the edge of a letter.
DARKER, LIGHTER, EDGE = 7., 10., .8
# Exposure as a share of the frame time. Sets the motion blur that is tried.
SHUTTER = .5
# A flying puck is black, small, and smeared by the shutter until it covers a
# tenth of the light. Compare its darkening with what black over the known print
# would give. Misaligned lettering darkens one side of a stroke and brightens the
# other, so it fails the longer of two windows. What remains is about even within
# a neighbourhood, so ask for more than that. Distant boards are noisier and
# their pucks darker. The limits apply at board heights of 16 and 44 pixels.
PUCK, FAINT, NOISE = 24., .04, 1.5
SURE_FAR, SURE_NEAR = .13, .055
# Largest puck smear, in board heights. Changing motion blur and a wobbling rail
# fit leave long or tall lines along the borders of a panel instead.
SMEAR_LENGTH, SMEAR_HEIGHT = 2.5, .5
# Many smears at once are lettering out of register. Allow for a few objects and
# believe a smear only if it stands out from the next strongest by this factor.
OBJECTS, STANDS_OUT = 5, 1.6
# Two panel changes within about a second mean an animated display. It counts
# as unknown until it has been still for that long.
CHANGE, UNSTEADY = .3, .5
# Nobody sees the print behind a player change. If the board around it has become
# this much lighter or darker since, in 8-bit levels, or was just replaced by
# something this different, then what is known there is out of date.
OUTDATED, REPLACED = 14., 30.


@dataclass
class Evidence:
    same: np.ndarray       # (rows, width) bool
    changed: np.ndarray    # (rows, width) bool
    smear: np.ndarray      # (rows, width) bool
    veil: np.ndarray       # (rows, width) float32, 0..1
    known: np.ndarray | None = None   # (rows, width) bool: print here can be relied on
    behind: np.ndarray | None = None  # (rows, width, 3) float32: that print, aligned
    diff: np.ndarray | None = None    # (rows, width, 3) float32: picture minus print
    times: np.ndarray | None = None   # (rows, width) uint8: agreeing observations before this one


def _peak(a, b, c):
    return float(np.clip(.5 * (c - a) / max(1e-6, 2 * b - a - c), -.5, .5))


def _highest(image):
    b, g, r = cv2.split(image)
    return cv2.max(cv2.max(b, g), r)


def _lowest(image):
    b, g, r = cv2.split(image)
    return cv2.min(cv2.min(b, g), r)


def _coarse(gray, plate, offset, reach):
    """Whole-strip shift near ``offset``, or None if the print is not there.

    Two halves are tried because players can cover either of them.
    """
    width = gray.shape[1]
    small = cv2.resize(gray, (width // 2, 8), interpolation=cv2.INTER_AREA)
    known = cv2.resize(plate, (plate.shape[1] // 2, 8), interpolation=cv2.INTER_AREA)
    size, best = width // 4, (0., None)
    for left in (width // 32, width // 2 - size - width // 32):
        block = small[:, left:left + size]
        middle = left + int(round(offset / 2))
        start, stop = max(0, middle - reach), min(known.shape[1], middle + size + reach)
        if stop - start < size + 2 or cv2.meanStdDev(block)[1].item() < 4:
            continue
        match = cv2.matchTemplate(known[:, start:stop], block, cv2.TM_CCOEFF_NORMED)
        _, strength, _, (i, _) = cv2.minMaxLoc(match)
        if strength > best[0]:
            best = strength, 2. * (start + i - left)
    return best[1] if best[0] > .55 else None


def align(gray, plate, offset, dx=0.):
    """Column map and row shift from the current strip to the plate.

    Corners have parallax and a zoom stretches the strip, so fit the shift in
    windows along the board. Windows without print keep the overall estimate.
    The last result is False if there was print to match and none was found.
    """
    height, width = gray.shape
    scale = width / 480
    if abs(dx) > 4 * scale:
        # The thumbnail estimate is off by many pixels in a hard pan.
        found = _coarse(gray, plate, offset, int(6 * scale + .35 * abs(dx)))
        if found is not None:
            offset = found
    reach = int(round(7 * scale)) + 2
    size, found, printed = min(int(112 * max(1., scale / 1.6)), width), [], 0
    for left in range(0, width - size + 1, size // 2):
        block = gray[3:-3, left:left + size]
        if cv2.meanStdDev(block)[1].item() < 6:
            continue
        start = max(0, int(round(left + offset)) - reach)
        stop = min(plate.shape[1], int(round(left + offset)) + size + reach)
        if stop - start < size + 2:
            continue
        printed += 1
        match = cv2.matchTemplate(plate[1:-1, start:stop], block, cv2.TM_CCOEFF_NORMED)
        _, strength, _, (i, j) = cv2.minMaxLoc(match)
        if strength < .6:
            continue
        sx = _peak(*match[j, i - 1:i + 2]) if 0 < i < match.shape[1] - 1 else 0.
        sy = _peak(*match[j - 1:j + 2, i]) if 0 < j < match.shape[0] - 1 else 0.
        found.append((left + size / 2, start + i + sx - left, j + sy - 2))
    x = np.arange(width, dtype=np.float32)
    if not found:
        return x + np.float32(offset), 0., printed == 0
    mid, move, dy = np.array(found).T
    if len(move) >= 3:
        # A window covered by players can lock on to them.
        smooth = np.array([np.median(move[max(0, k - 1):k + 2]) for k in range(len(move))])
        move = np.where(np.abs(move - smooth) > 1.5 * scale, smooth, move)
    return (x + np.interp(x, mid, move)).astype(np.float32), float(np.median(dy)), True


class PrintMemory:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.plate = None      # (rows, width, 3) uint8: board last seen without foreground
        self.age = None        # agreeing observations. Zero: nothing is known here
        self.miss = None       # consecutive pictures that disagreed
        self.churn = None      # how often the print here was replaced lately
        self.drift = None      # change of the board around a covered place since it was last seen
        self.speed = 0.
        self.x0 = 0

    def update(self, strip: np.ndarray, x0: int, dx: float, score: np.ndarray,
               height: float | None = None, smears: bool = True) -> Evidence:
        """Compare a uint8 BGR strip whose column 0 is frame column ``x0``.

        ``dx`` is the camera motion since the last call. ``height`` is the
        height of the boards in frame pixels. Without ``smears`` nobody looks for
        faint pucks.
        """
        height = float(height or len(strip))
        clear = score < LEARN_BELOW
        found = False
        if self.plate is not None and self.plate.shape[0] == strip.shape[0]:
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            cols, dy, found = align(gray, cv2.cvtColor(self.plate, cv2.COLOR_BGR2GRAY), x0 - self.x0 - dx, dx)
        if not found:
            # First picture, or none of the print is where it should be.
            self.plate, self.x0 = strip.copy(), x0
            self.age = clear.astype(np.uint8)
            self.miss = np.zeros_like(self.age)
            self.churn, self.speed = np.zeros(clear.shape, np.float32), abs(dx)
            self.drift = np.zeros((*clear.shape, 3), np.float32)
            return Evidence(*np.zeros((3, *clear.shape), bool), np.zeros(clear.shape, np.float32))
        rows, width = clear.shape
        inside = (cols >= 0) & (cols <= self.plate.shape[1] - 1)
        mx = np.broadcast_to(cols, (rows, width)).copy()
        my = np.broadcast_to(np.arange(rows, dtype=np.float32)[:, None] + np.float32(dy), (rows, width)).copy()
        near = cols.round().astype(int).clip(0, self.plate.shape[1] - 1)
        plate = cv2.remap(self.plate, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        age, miss, churn = self.age[:, near], self.miss[:, near], self.churn[:, near]
        age[:, ~inside] = 0
        churn[:, ~inside] = 0
        times = age.copy()

        # Residual registration error is shared by a whole neighbourhood. An
        # object is not. Pick one small shift per neighbourhood, then compare.
        # A camera that speeds up or brakes also changes the motion blur. Then
        # try the sharper picture with the missing blur added.
        pairs = [(strip, plate, 0.)]
        for shift in (-.5, .5):
            pairs.append((strip, cv2.remap(self.plate, mx + np.float32(shift), my, cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE), .4))
        smear = SHUTTER * abs(dx * dx - self.speed * self.speed) ** .5
        if smear >= 1.5:
            size = (int(smear) | 1, 1)
            now, base = strip.astype(np.float32), plate.astype(np.float32)
            if abs(dx) > self.speed:
                pairs.append((now, cv2.blur(base, size), .4))
            else:
                pairs.append((cv2.blur(now, size), base, .4))
        self.speed = abs(dx)
        best = cost = behind = None
        for seen, ref, handicap in pairs:
            weight = cv2.min(_highest(cv2.absdiff(seen, ref)), 30.).astype(np.float32, copy=False)
            weight = cv2.blur(weight, (25, 9)) + np.float32(handicap)
            if best is None:
                cost, behind = weight, ref.astype(np.float32)
                best = cv2.subtract(seen, ref, dtype=cv2.CV_32F)
            else:
                pick = cv2.compare(weight, cost, cv2.CMP_LT)
                cost = cv2.min(cost, weight)
                cv2.copyTo(cv2.subtract(seen, ref, dtype=cv2.CV_32F), pick, best)
                cv2.copyTo(ref if ref.dtype == np.float32 else ref.astype(np.float32), pick, behind)
        kernel = np.ones((5, 3), np.uint8)
        contrast = _highest(cv2.subtract(cv2.dilate(plate, kernel), cv2.erode(plate, kernel))).astype(np.float32)
        slack = EDGE * contrast
        known = age > 0
        differs = (-_lowest(best) > DARKER + slack) | (_highest(best) > LIGHTER + slack)
        match = known & ~differs

        # A new panel, a change of motion blur or a slip of the alignment differ
        # all over a panel. Take the current picture there at once, or the
        # plate turns into a collage. Something small and isolated may be in
        # front of the board, so keep the print that is known behind it.
        wide = (max(61, int(3 * height)) | 1, 15)
        panel = cv2.blur((known & differs & clear).astype(np.float32), wide) > SPREAD
        miss = np.where(match | ~clear, 0, np.minimum(miss, 250) + 1).astype(np.uint8)
        replaced = known & differs & panel & clear
        fresh = ~known | replaced | (miss >= ADOPT_SPOT)
        age = np.where(fresh, clear, np.where(match, np.minimum(age, 250) + 1, age)).astype(np.uint8)
        miss[fresh] = 0
        refresh = fresh | (match & clear)
        drift = self.drift[:, near]
        outdated = self._outdated(strip, plate, drift, known & clear & (match | replaced), known & ~refresh, height)
        age[outdated] = 0
        drift[refresh | outdated | ~known] = 0
        cv2.copyTo(strip, refresh.view(np.uint8), plate)
        # Scrolling and colour-cycling panels never settle. Say nothing there.
        # Someone in front of a panel that changes colour was adopted with it.
        solid = cv2.blur(replaced.astype(np.float32), wide) > .4
        churn = churn * .97 + CHANGE * solid
        usable = (age >= TRUSTED) & (churn < UNSTEADY) & ~panel
        smear, veil = self._smears(behind, best, usable, height) if smears else (np.zeros_like(usable), None)
        self.plate, self.age, self.miss, self.churn, self.drift, self.x0 = plate, age, miss, churn, drift, x0
        return Evidence(match & usable, usable & differs, smear, veil, usable, behind, best, times)

    @staticmethod
    def _outdated(strip, plate, drift, seen, covered, height):
        """Covered places whose surroundings are no longer what they were. Adds to ``drift``."""
        if not covered.any():
            return covered
        rows, width = seen.shape
        small, size = (max(1, width // 4), rows // 2), (max(9, int(height / 3)) | 1, 9)
        step = cv2.subtract(strip, plate, dtype=cv2.CV_32F)
        step[~seen] = 0

        def around(values):
            return cv2.blur(cv2.resize(values, small, interpolation=cv2.INTER_AREA), size)

        share = around(seen.astype(np.float32))
        enough = share > .05
        share = np.where(enough, share, np.inf).astype(np.float32)
        swapped = (around(_highest(cv2.absdiff(step, 0.))) / share > REPLACED).astype(np.float32)
        move = cv2.resize(around(step) / share[..., None], (width, rows), interpolation=cv2.INTER_LINEAR)
        drift[covered] += move[covered]
        far = _highest(np.abs(drift)) > OUTDATED
        return covered & (far | (cv2.resize(swapped, (width, rows), interpolation=cv2.INTER_NEAREST) > 0))

    @staticmethod
    def _smears(print_, diff, usable, height):
        """Find faint puck smears and measure how much of the print they hide."""
        rows = len(usable)
        room = np.maximum(print_ - np.float32(PUCK), 0)
        # Least squares over the three channels. Black print carries no weight.
        total = np.ones((1, 3), np.float32)
        where = usable.astype(np.float32)
        num = -cv2.transform(cv2.multiply(room, diff), total) * where
        den = cv2.transform(cv2.multiply(room, room), total) * where

        def opacity(size):
            return cv2.blur(num, size) / (cv2.blur(den, size) + 1200.)

        near = float(np.clip((height - 16.) / 28., 0., 1.))
        short = opacity((5 + 2 * round(near), 3))
        noise = cv2.blur(np.minimum(np.abs(short), .3), (max(61, int(2 * height)) | 1, 15))
        level = np.minimum(short, 1.3 * opacity((9 + 2 * round(2 * near), 3))) - NOISE * noise
        # Rails move by a fraction of a row when the camera tilts.
        level[:2] = level[-2:] = 0
        faint = (level > FAINT).view(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(faint, ltype=cv2.CV_32S)
        limit = SURE_FAR + near * (SURE_NEAR - SURE_FAR)
        peak = np.zeros(n, np.float32)
        spots = level > .6 * limit
        np.maximum.at(peak, labels[spots], level[spots])
        compact = (stats[:, cv2.CC_STAT_WIDTH] <= max(16., SMEAR_LENGTH * height)) \
            & (stats[:, cv2.CC_STAT_HEIGHT] <= SMEAR_HEIGHT * rows)
        compact[0] = False
        rivals = np.sort(peak[compact])[::-1]
        sure = peak > max(limit, STANDS_OUT * rivals[OBJECTS] if len(rivals) > OBJECTS else 0.)
        # A weak blob can be much larger than the puck within it.
        found = (sure & compact)[labels] & (level > max(.054, .6 * limit))
        # The rim of a smear is too faint to detect. Shading the clean board a
        # little there by mistake is harmless, so measure it generously.
        weak = cv2.dilate((sure & compact)[labels].view(np.uint8), np.ones((3, 5), np.uint8))
        weak |= cv2.dilate(found.view(np.uint8), np.ones((9, 2 * round(.5 * height) + 1), np.uint8))
        veil = np.clip(cv2.blur(num, (3, 3)) / (cv2.blur(den, (3, 3)) + 1200.), 0, 1) * weak
        return found, veil.astype(np.float32)


def shade(field, veil):
    """Lay the measured puck smears over the clean board colours.

    A smear that is too faint to be told apart from print is still seen in the
    output this way. Every compositor samples this field, so they stay alike.
    """
    if veil is None or not veil.any():
        return field
    if len(field) != len(veil):
        veil = cv2.resize(veil, (veil.shape[1], len(field)), interpolation=cv2.INTER_LINEAR)
    return (field + veil[..., None] * (PUCK - field)).astype(field.dtype)
