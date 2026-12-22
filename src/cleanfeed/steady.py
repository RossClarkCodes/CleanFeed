"""Stabilise the decision to erase a print pixel, without averaging frames."""
from __future__ import annotations

import cv2
import numpy as np

from .consensus import InkConsensus, _bounds, _Columns


def _registered(gray, old, offset):
    """Estimate motion of lettering locally along a straightened board.

    Rink corners have parallax. The crowd's translation can be several pixels
    different from the translation of the board beneath it.
    """
    width = gray.shape[1]
    prior_width = old.shape[1]
    shift = int(round(offset))
    xs, ds = [], []
    for mid in range(60, width, 128):
        left, right = mid - 52, min(mid + 52, width)
        if left + shift < 0 or right + shift > prior_width:
            continue
        start = max(0, left + shift - 14)
        stop = min(prior_width, right + shift + 14)
        target = gray[4:-4:2, left:right]
        window = old[4:-4:2, start:stop]
        match = cv2.matchTemplate(window, target, cv2.TM_CCOEFF_NORMED)
        _, strength, _, peak = cv2.minMaxLoc(match)
        if .58 < strength < 1.00001 and cv2.meanStdDev(target)[1].item() > 7:
            xs.append(mid)
            ds.append(start + peak[0] - left)
    x = np.arange(width)
    return x + (np.interp(x, xs, ds).round().astype(int) if xs else shift)


def _stationary_ink(gray, prior, score, occ, height, similar, consistent):
    """Reject repeated neutral lettering and dense, exposed print.

    A transient dark object must still be visible over either type of print.
    Test the current samples against the registered source, independently
    of the foreground score. Keep all obstructions across the lower rail.
    """
    blocked = cv2.dilate(occ[None].astype(np.uint8), np.ones((1, 15), np.uint8))
    weaker = (score < -.6) & (gray > 28) & (gray < 166)
    # Require both a nearby stroke and a pale surrounding surface. A
    # low-contrast puck inside a solid panel must not match a text edge.
    white = cv2.dilate(gray, np.ones((9, 11), np.uint8)) > 164
    detail = cv2.blur(cv2.compare(gray, 155, cv2.CMP_LT), (21, 15)) > 27
    repeat = similar & consistent & weaker & white & detail
    # Broad printed silhouettes can touch both rails. Limit the extra
    # suppression to a continuous dark component with a wide base on the
    # exposed plate. Check the support in both original frames.
    deep = ((gray < 108).sum(0) >= 24) & (blocked[0] == 0)
    if deep.sum() > .5 * height:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(gray, 108, cv2.CMP_LT))
        for index, (x, _y, w, h, area) in enumerate(stats[1:], 1):
            if h < 30 or w < 1.2 * height or w > min(4 * height, .25 * gray.shape[1]) or area < 16 * w:
                continue
            box = np.s_[:, x:x + w]
            if blocked[box].mean() > .60:
                continue
            component = labels[box] == index
            if component[-5:].mean() < .63 or component[:5].mean() < .24:
                continue
            old, now = prior[box], gray[box]
            if (old[component] < 125).mean() < .90 or (score[box][component] > 4.).mean() > .70:
                continue
            # Keep new dark objects, even if the ad behind them is dark.
            low = cv2.erode(old, np.ones((5, 7), np.uint8))
            new = cv2.compare(cv2.subtract(low, now), 4, cv2.CMP_GT)
            # Also retain a faint horizontal streak if it stops moving.
            dip = cv2.morphologyEx(now, cv2.MORPH_BLACKHAT, np.ones((7, 1), np.uint8))
            flat = cv2.absdiff(cv2.blur(now, (5, 1)), now) < 4
            faint = ((now < 60) & flat & (dip >= 5) & (dip <= 35)).astype(np.uint8)
            streak = cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((1, 6), np.uint8))
            uniform = cv2.blur(flat.astype(np.float32), (9, 9)) > .94
            # A stopped puck creates its own edges in the flatness map.
            # Test the closed background so those edges cannot veto it.
            background = cv2.add(now, dip)
            patch = np.ones((7, 7), np.uint8)
            smooth = cv2.dilate(background, patch) - cv2.erode(background, patch) <= 4
            line = ((now < 65) & smooth & (dip >= 5)).astype(np.uint8)
            stopped = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
            keep = cv2.dilate(new | stopped | (streak & uniform), np.ones((3, 3), np.uint8))
            clear = (keep == 0) & (now > 20) & (score[box] < 8.)
            if blocked[box].any():
                # A skater can lean well beyond the contact with the rail.
                guard = cv2.dilate(blocked[box], np.ones((1, int(.8 * height) | 1), np.uint8))
                clear &= (guard == 0) | ((score[box] < 0.) & (now > 50))
            repeat[box] |= component & clear
    return repeat & (blocked == 0)


class BoardLock:
    """Wait for sustained detection after a loss within a continuous shot.

    The first loss costs three frames. If the rail keeps appearing and
    disappearing, wait longer. Cuts and sustained lock clear the penalty.
    The original picture always wins on a failed detection.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.run = 0
        self.wait = 0

    def update(self, detected, cut=False):
        if cut:
            self.reset()
        if not detected:
            if self.run:
                self.wait = min(12, max(3, 2 * self.wait))
            self.run = 0
            return False
        self.run += 1
        if self.run >= 36:
            self.wait = 0
        return self.run > self.wait


class BoardHistory:
    """Only suppress a new mask fringe when the same ink was just cleaned.

    Newly arriving colours and dark equipment always win. The reference
    contains original observations only, never a rendered or frozen player.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.ink = InkConsensus()
        self.coords = None
        self.shift = 0.
        self.graphic = False
        self.clear_frames = 0

    def preserve_graphic(self, strip, mask, occ):
        """Avoid breaking up full-board graphics such as a goal celebration.

        When dark coverage dominates, a background cannot reliably be
        separated from uniforms. Also reject mixed panels when the key
        leaves large unsupported holes in solid colour. Require bright
        boards to return consistently before switching back.
        """
        sample = strip[4:-4:4, ::4].astype(np.uint8)
        dark = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) < 110
        fraction = dark.mean()
        if fraction < .28 and not self.graphic:
            return False
        solid = (dark.sum(0) >= 5).mean()
        shared = spread = 0.
        if fraction >= .28 and solid >= .17:
            # Separate a continuous field from unrelated sponsor colours.
            # Enough of the same material must span distant board sections.
            colour = np.median(sample[dark], axis=0).astype(np.int16)
            match = dark & (np.abs(sample - colour).max(2) < 28)
            shared = match.mean()
            spread = min(part.mean() for part in np.array_split(match, 3, axis=1)) if match.shape[1] >= 3 else 0.
        if self.graphic:
            clear = fraction < .34 or solid < .17 or shared < .22
            self.clear_frames = self.clear_frames + 1 if clear else 0
            self.graphic = self.clear_frames < 4
        elif fraction > .42 and solid > .30 and shared > .39 and spread > .13:
            unsupported = (mask[4:-4:4, ::4] & ~occ[None, ::4] & dark).mean()
            if fraction > .68 or unsupported > .07:
                self.graphic = True
                self.clear_frames = 0
        return self.graphic

    def update(self, strip, mask, g, dx, score, occ=None, moving=None):
        prev = self.previous
        height = np.median(g.kick_top - g.board_top)
        if height < 31:
            self.reset()
            return mask
        pixels = strip.astype(np.uint8)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        shift = dx
        grid = matched = self.coords = None
        if prev is not None and mask.any() and abs(dx) < .055 * g.width:
            image, prior_gray, prior_mask, x0 = prev
            coords = _registered(gray, prior_gray, g.x0 - x0 - dx)
            # Dense lettering tracks the camera at rink depth more closely
            # than the crowd or the centre of the ice does.
            shift = g.x0 - x0 - np.median(coords - np.arange(len(coords)))
            self.coords = coords
            inside = (coords >= 0) & (coords < image.shape[1])
            # Use one column map for the source and both colour bounds.
            # Clipping first also replicates edge pixels inside the blur.
            grid = _Columns(coords.clip(0, image.shape[1] - 1), len(gray), image.shape[1])
            matched = cv2.inRange(cv2.absdiff(pixels, grid.sample(image)), (0, 0, 0), (29, 29, 29)) > 0
            matched &= inside[None]
            # Reuse the prior envelope when that exact source image will
            # be used again by the longer history.
            if self.ink.frames and self.ink.frames[-1][0] is image:
                ref = self.ink.frames[-1]
                upper, lower = _bounds(image, ref[2], ref[5])
            else:
                upper, lower = _bounds(image, (~prior_mask).view(np.uint8), [])
            high, low = grid.sample(upper), grid.sample(lower)
            match = cv2.max(cv2.subtract(pixels, high), cv2.subtract(low, pixels))
            similar = cv2.inRange(match, (0, 0, 0), (13, 13, 13)) > 0
            b, green, red = cv2.split(pixels)
            chroma = cv2.max(b, cv2.max(green, red)) - cv2.min(b, cv2.min(green, red))
            safe = (score < 1.25) & (gray > 45) & (chroma > 12)
            safe &= (gray < 182) | (chroma > 36)
            # A change to a new panel invalidates old edge evidence locally.
            prior = grid.sample(prior_gray)
            delta = cv2.absdiff(gray, prior)
            # With an odd area, averaging 0/255 bytes and testing >127
            # gives the same strict majority as averaging 0/1 floats.
            consistent = cv2.blur(cv2.compare(delta, 28, cv2.CMP_LT), (19, 9)) > 127
            remove = similar & safe & consistent
            if occ is not None and g.width >= 480:
                print_mask = _stationary_ink(gray, prior, score, occ, height, similar, consistent)
                if moving is not None:
                    new = cv2.subtract(cv2.erode(prior, np.ones((3, 3), np.uint8)), gray)
                    dark = cv2.blur(cv2.compare(prior, 112, cv2.CMP_LT), (15, 9)) > 128
                    print_mask &= (moving == 0) | ((new < 5) & (gray > 20) & dark)
                    remove &= (moving == 0) | (gray > 58)
                remove |= print_mask
            mask = mask & ~(remove & inside[None])
        self.previous = pixels, gray, mask, g.x0
        self.shift = shift
        if occ is not None:
            return self.ink.update(pixels, gray, mask, g.x0, shift, occ, score, moving, grid, matched)
        return mask

