"""Locate rink-line anchors on the kickplate in detector-scale BGR."""

from typing import NamedTuple

import numpy as np


class Stripe(NamedTuple):
    """Native, absolute column boundaries of a verified crossing."""

    left: float
    right: float
    red: bool


# Rays originate on the kickplate. Perspective can reverse the sign of
# their slope as a camera passes from one side of the rink to the other.
_DEPTH = np.arange(4, 47, 2)
_RAYS = np.linspace(-1.25, 1.25, 29)[:, None] * _DEPTH


def _on_ice(small, cx, cy, red, narrow):
    """Require the coloured stroke to continue into light ice below the board."""
    rows = cy + _DEPTH
    x = np.rint(cx + _RAYS).astype(int)
    inside = (x >= 0) & (x < small.shape[1]) & (rows < len(small))
    b, g, r = small[rows.clip(max=len(small) - 1), x.clip(0, small.shape[1] - 1)].astype(np.int16).T
    tint = r - np.maximum(b, g) if red else b - np.maximum(r, g)
    good = (tint >= (6 if narrow else 14 if red else 9)) & (np.minimum(b, r) > 115) & (g > 110)
    good = good.T & inside
    return np.any((good.sum(1) >= (10 if narrow else 9)) & (good[:, :9].sum(1) >= 3))


def find_lines(small, g, width):
    """Find vertical marks without interpreting a board advertiser as a line."""
    if g is None or g.width < 8 or len(small) < 3 or not small.shape[1]:
        return []
    scale = width / small.shape[1]
    x = np.arange(round(g.x0 / scale), min(small.shape[1], round(g.x1 / scale)))
    j = np.clip(np.rint((x + 0.5) * scale - 0.5).astype(int) - g.x0, 0, g.width - 1)
    top = g.kick_top[j] / scale
    low = g.kick_bottom[j] / scale
    height = top - g.board_top[j] / scale
    y = np.floor((top + low) * 0.5).astype(int).clip(1, len(small) - 2)
    kick = small[y - 1, x].astype(np.int16)
    kick += small[y, x]
    kick += small[y + 1, x]
    b, v, r = (kick // 3).T
    blue = (b > 60) & (b - v > 7) & (b - r > 15) & (r < 128)
    scarlet = (r > 85) & (v < 108) & (r - v > 47) & (r - b > 36)
    yellow = (r > 135) & (v > 108) & (v - b > 30)
    # Compression can split a printed red centre into two islands.
    scarlet[1:-1] |= scarlet[:-2] & scarlet[2:]
    found = []
    for red, signal in ((False, blue), (True, scarlet)):
        if not signal.any():
            continue
        for a, z in np.flatnonzero(np.diff(np.pad(signal.view(np.uint8), 1))).reshape(-1, 2):
            m = (a + z) // 2
            h = height[m]
            if h < 9 or z - a > 0.65 * h or (not red and z - a < 2):
                continue
            cx = x[0] + (a + z - 1) * 0.5
            cy = round(low[m])
            narrow = z - a < 0.105 * h
            before = yellow[max(0, a - 7) : a].sum() >= 3
            after = yellow[z : z + 7].sum() >= 3
            if red and not (before and after):
                continue
            if not red and not (before or after):
                continue
            # A vertical blue strip can meet a player or leave the frame
            # before the ice is visible. Accept only sustained blue paint.
            ys = np.rint(top[m] - h * np.arange(0.1, 1.0, 0.1)).astype(int)
            if ys.min() < 0 or ys.max() >= len(small):
                continue
            sample = small[ys[:, None], x[a:z]].astype(np.int16)
            sb, sg, sr = sample.transpose(2, 0, 1)
            stroke = (sr - np.maximum(sb, sg) > 34) if red else (sb - np.maximum(sr, sg) > 24)
            full = (stroke.mean(0) > 0.84).sum() >= max(2, 0.54 * (z - a))
            full = full and before and after and z - a >= 0.14 * h and np.ptp(sample[:, (z - a) // 2], axis=0).max() < 76
            if red or not full:
                # An ice stroke anchored behind a player must not qualify
                # their sweater. Require bright ice right at the junction.
                if cy + 8 >= len(small):
                    continue
                start = small[cy + 2 : cy + 8, x[a:z]]
                if (start.min(2) > 116).mean() < 0.64:
                    continue
            if red and not narrow:
                # The centre stripe is broader on ice than at the kick.
                # A red jersey can have exposed ice between the legs but
                # rarely a broad stripe at the base of both skates.
                swatch = small[cy + 4 : cy + 18, max(0, m + x[0] - 4) : m + x[0] + 5].astype(np.int16)
                sb, sg, sr = swatch.transpose(2, 0, 1)
                tint = sr - np.maximum(sb, sg)
                if (tint > 12).mean() < 0.31 or (sg < 103).mean() > 0.13:
                    continue
            if red and narrow and stroke.mean(0).max() < 0.76:
                continue
            if (red or not full) and not _on_ice(small, cx, cy, red, narrow):
                continue
            left, right = x[0] + a, x[0] + z
            found.append(Stripe(float(left * scale), float(right * scale), red))
    return found


def protect_paint(strip, mask, protected, anchors, g):
    """Keep the original stripe, including its soft margins and any crossing.

    The stripe on the ice is only a location cue. On some feeds the board
    above centre ice has no red paint. Look for a tall, narrow stroke in
    the current full-width strip before restoring any part of the board.
    """
    for left, right, red in anchors:
        mid = (left + right) * 0.5 - g.x0
        j = max(0, min(g.width - 1, round(mid)))
        height = g.kick_top[j] - g.board_top[j]
        size = right - left
        margin = max(3.0, 0.16 * height)
        start = max(0, int(left - g.x0 - margin))
        stop = min(g.width, int(np.ceil(right - g.x0 + margin)))
        if stop - start < 3 or height < 9:
            continue
        b, green, r = strip[2:-2, start:stop].astype(np.float32, copy=False).transpose(2, 0, 1)
        tint = r - np.maximum(b, green) if red else b - np.maximum(r, green)
        ink = tint > (36 if red else 23)
        if red:
            # Orange lettering can reach both rails and sit above a goal
            # line. Real red paint has little green relative to blue and
            # has clear borders, even on a tightly framed end board.
            ink &= (green - b < 24) & (green < 121)
            if np.mean(tint[:, :2] > 29) > 0.18 or np.mean(tint[:, -2:] > 29) > 0.18:
                continue
        # A slanted mark shifts sideways slightly between its two ends.
        # Require aligned evidence right up to each rail. A printed letter
        # centred above a red tick usually falls short of one or both.
        x = np.arange(start, stop) + 0.5
        core = abs(x - mid) <= 0.5 * size + 1
        rows = ink[:, core].sum(1)
        minimum = max(1, round(0.30 * size))
        on = rows >= minimum
        if on.mean() < (0.88 if red else 0.62) or on[:5].sum() < (4 if red else 2) or on[-5:].sum() < (4 if red else 2):
            continue
        strong = ink.mean(0) > (0.76 if red else 0.48)
        if (strong & core).sum() < max(1, 0.27 * size):
            continue
        # A solid sponsored background can meet the ice stroke too.
        # It cannot supply a narrow, distinct stripe.
        if strong.sum() > max(size * 1.85, 0.45 * height):
            continue
        band = np.flatnonzero(strong & (abs(x - mid) < 0.5 * size + 0.09 * height))
        if not band.size:
            continue
        pad = max(2, round(height * 0.05))
        lo = max(start, start + int(band[0]) - pad)
        hi = min(stop, start + int(band[-1]) + pad + 1)
        mask[:, lo:hi] = True
        protected[:, lo:hi] = True
