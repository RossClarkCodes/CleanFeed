"""Keep the frame of the goal where it crosses the boards.

The network recognises the posts but not the middle of the bar, which is a
thin line with plain board on both sides. The frame is one red outline that
stands on the ice, so follow it from a part that was recognised.
"""
from __future__ import annotations

import cv2
import numpy as np

# Red paint has about as much green as blue. Orange has more green, pink less.
TINT, WARM, COOL = 30, 24, 45
# The bar is at most a few of the 32 rows thick.
BAR = 7
# Columns searched for a post on each side of the end of the bar.
POST = 4
# Shortest visible piece of the bar, in board heights.
REACH = .45
# A bar is straight, to within this many rows, and close to level in the frame.
BEND, SLOPE = 1.5, .5
# Nothing rises above the bar. Print does, so allow unrecognised red there only
# up to this share of the bar. Glare hides at most this much of a bar, again in
# board heights, and leaves this much tint.
ABOVE, GLARE, FAINT = 1., .25, 16
# The rim of an orange letter passes for red, but the letter continues above it.
# A yellow kick plate below the bar is harmless.
LETTER, NEAR = .3, 6
# A bar ends at its post, and red lettering may follow. Anything wider than this
# many board heights is a player in front of the bar.
STOUT = .25


# On distant boards: widest post and longest bar beside it, in board heights.
WIDE, LONG = .4, 2.5


def _lowest_run(part):
    """Last row and length of the lowest run in each column of a component."""
    flipped = part[::-1]
    first = flipped.argmax(0)
    below = np.arange(len(part))[:, None] >= first
    run = (below & ((below & ~flipped).cumsum(0) == 0)).sum(0)
    return len(part) - 1 - first, run


def _follow(faint, tilt, level, start, step, gap, stout):
    """Walk along the line up to a post, or until the paint is missing for ``gap`` columns."""
    rows, width = faint.shape
    end, post = start, 0
    # Begin a little earlier: the known piece may reach past the post already.
    col = int(np.clip(start - step * round(gap), 0, width - 1))
    while 0 <= col + step < width and (col - end) * step <= gap:
        col += step
        row = tilt * col + level
        lo, hi = max(0, round(row - BEND)), min(rows, round(row + BEND) + 1)
        if hi <= lo:
            break
        if hi <= rows - 6 and faint[hi:, max(0, col - 1):col + 2].any(1).mean() > .8:
            post += 1
        elif 0 < post <= stout:
            return max(start * step, (col - step) * step) * step
        else:
            post = 0
        if (col - end) * step > 0 and faint[lo:hi, col].any():
            end = col
    return end


def goal_frame(strip, score, height):
    """Return the pixels of every visible goal frame in a (32, width, 3) BGR strip, or None."""
    image = strip.astype(np.uint8, copy=False)
    b, g, r = cv2.split(image)
    tint = cv2.subtract(r, cv2.max(b, g))
    red = tint > TINT
    if not red[-3:].any():
        return None
    orange = red & (cv2.subtract(g, b) >= WARM)
    hue = (cv2.subtract(g, b) < WARM) & (cv2.subtract(b, g) < COOL)
    red &= hue
    faint = (tint > FAINT) & hue
    # A net cord or a reflection can interrupt the outline for a pixel or two.
    whole = cv2.morphologyEx(red.view(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(whole, connectivity=8, ltype=cv2.CV_32S)
    size = max(6., REACH * height)
    found = None
    for k in range(1, n):
        x, y, w, h, _ = stats[k]
        if w < size or y + h < len(red) - 2:
            continue
        part = labels[y:y + h, x:x + w] == k
        # The network has to agree that part of it stands in front of the board.
        if ((score[y:y + h, x:x + w] > 1) & part)[max(0, 16 - y):].sum() < 6:
            continue
        last, run = _lowest_run(part)
        cols = np.flatnonzero(run <= BAR)
        if len(cols) < size:
            continue
        middle = last[cols] - (run[cols] - 1) / 2
        # A median over pairs ignores a logo or a glove that touches the bar.
        half = len(cols) // 2
        tilt = float(np.median((middle[half:2 * half] - middle[:half]) / (cols[half:2 * half] - cols[:half])))
        level = float(np.median(middle - tilt * cols))
        on = np.abs(middle - tilt * cols - level) < BEND
        if on.sum() < max(size, .5 * len(cols)) or abs(tilt) * height / len(red) > SLOPE:
            continue
        rows = np.arange(h)[:, None]
        line = tilt * np.arange(w) + level
        above = part & (rows < line - BAR / 2 - 1) & (score[y:y + h, x:x + w] <= 0)
        bar = run[cols[on]].sum()
        if above.sum() > ABOVE * bar:
            continue
        rows = np.arange(len(red))[:, None] - y
        letter = orange[:, x:x + w] & (rows < line - 1) & (rows > line - 1 - NEAR)
        if letter[:, cols[on]].sum() > LETTER * bar:
            continue
        level += y - tilt * x
        gap = max(3, GLARE * height)
        stout = max(5, STOUT * height)
        left = _follow(faint, tilt, level, x + cols[on][0], -1, gap, stout)
        right = _follow(faint, tilt, level, x + cols[on][-1], 1, gap, stout)
        span = np.arange(left, right + 1)
        near = np.abs(np.arange(len(red))[:, None] - tilt * span - level) <= BAR / 2 + .5
        found = np.zeros(red.shape, np.uint8) if found is None else found
        found[:, left:right + 1] |= faint[:, left:right + 1] & near
        for end in (left, right):
            # The post below the end of the bar, if it is there down to the ice.
            top = int(np.clip(round(tilt * end + level), 0, len(red) - 1))
            post = slice(max(0, end - POST), end + POST + 1)
            if faint[top:, post].any(1).mean() > .8:
                found[top:, post] |= faint[top:, post]
    if found is None:
        return None
    # Include the soft edge of the paint.
    return cv2.dilate(found, np.ones((3, 3), np.uint8)) > 0


def _paint(image):
    b, g, r = cv2.split(image)
    return (cv2.subtract(r, cv2.max(b, g)) > TINT) & (cv2.subtract(g, b) < WARM) & (cv2.subtract(b, g) < COOL)


def _bar(red, start, step, level, limit):
    """Pixels of a thin line that leaves a post sideways, or None if the post is the rim of an area."""
    line = np.zeros(red.shape, bool)
    for k in range(limit):
        x = start + k * step
        if not 0 <= x < red.shape[1]:
            break
        near = np.flatnonzero(red[max(0, level - 1):level + 3, x])
        if not len(near):
            break
        low = high = max(0, level - 1) + near[0]
        while low > 0 and red[low - 1, x]:
            low -= 1
        while high < len(red) - 1 and red[high + 1, x]:
            high += 1
        if high - low >= BAR:
            # A player or a letter in front of the bar. Beside the post itself it is a red panel.
            return None if k < 2 else line
        line[low:high + 1, x], level = True, low
    return line


def goal_posts(access, g, strip):
    """Posts of a small, distant goal, with the bar as far as it can be seen, or None.

    ``strip`` holds single picture pixels (rows, width, 3). A goal stands still
    before the boards, so the print memory takes it for print. But no print runs
    on through the kick plate and over the ice.
    """
    red = _paint(strip.astype(np.uint8, copy=False))
    if not red[-2:].any():
        return None
    height = g.kick_top - g.board_top
    # The far post can end just below the plate.
    down = np.stack((.5 * (g.kick_top + g.kick_bottom), g.kick_bottom + .05 * height))
    y = np.rint(down).astype(int).clip(0, access.height - 1)
    x = np.broadcast_to(np.arange(g.x0, g.x1), y.shape)
    # A post is not quite upright. Allow it one column.
    below = cv2.dilate(_paint(access.sample_points(y, x)).view(np.uint8), np.ones((1, 3), np.uint8)) > 0
    foot = np.flatnonzero(below.all(0) & red[-2:].any(0))
    tall = float(np.median(height))
    whole = cv2.morphologyEx(red.view(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)) > 0
    whole[-1] |= whole[-2]
    found = None
    for part in np.split(foot, np.flatnonzero(np.diff(foot) > 1) + 1):
        if not 0 < len(part) <= max(4., WIDE * tall):
            continue
        run = whole[::-1, part].cumprod(0).sum(0)
        top = len(red) - int(run.max())
        if run.max() < BAR:
            continue
        limit = int(LONG * tall)
        sides = [_bar(red, part[0] - 1, -1, top, limit), _bar(red, part[-1] + 1, 1, top, limit)]
        if any(side is None for side in sides):
            continue
        found = np.zeros(red.shape, bool) if found is None else found
        found[:, part] |= whole[:, part] & (np.arange(len(red))[:, None] >= len(red) - run)
        found |= sides[0] | sides[1]
    if found is None:
        return None
    return cv2.dilate(found.view(np.uint8), np.ones((3, 3), np.uint8)) > 0
