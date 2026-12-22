"""Track sloped sponsor panels on the glass above the far corners.

Work at detector resolution. Accept a panel only when a broad patch above the
boards has two long parallel edges following the bend. Keep the shot overlay
out of both detection and painting. Coordinates are in thumbnail pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Panel:
    left: float
    right: float
    y: float                  # lower edge at horizontal midpoint
    slope: float
    height: float
    colour: bool = False
    ink: str = ''

    @property
    def centre(self):
        return (self.left + self.right) * .5

    def base(self, x):
        return self.y + self.slope * (x - self.centre)

    def moved(self, dx, dy):
        return Panel(self.left + dx, self.right + dx, self.y + dy, self.slope, self.height, self.colour, self.ink)


def _line(x, y, keep):
    xx, yy = x[keep], y[keep]
    u = xx - xx.mean()
    slope = float(u @ yy) / max(1., float(u @ u))
    return slope, float(yy.mean() - slope * xx.mean())


def _proposals(gray, rail, height):
    h, w = gray.shape
    top = (rail - 3.85 * height).clip(0, h - 1)
    bot = (rail - .82 * height).clip(0, h - 1)
    y0, y1 = int(top.min()), int(bot.max())
    if y1 - y0 < 9:
        return
    row = np.arange(y0, y1)[:, None]
    bright = ((gray[y0:y1] >= 106) & (row >= top) & (row <= bot)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8), anchor=(1, 1))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, lbl, stats, _ = cv2.connectedComponentsWithStats(bright)
    for j in np.flatnonzero((stats[:, 2] > 19) & (stats[:, 4] > 160)):
        if not j:
            continue
        x, y, cw, ch, count = map(int, stats[j])
        size = height[x + cw // 2]
        if not 1.25 * size < cw < 8 * size or ch < .58 * size or ch > 4.8 * size:
            continue
        local = lbl[y:y + ch, x:x + cw] == j
        u = np.arange(cw) - cw * .5
        low = ch - 1 - local[::-1].argmax(0) + y + y0 + 1.
        up = local.argmax(0) + y + y0 + 1.
        tilt = (rail[x + cw - 1] - rail[x]) / cw
        if abs(tilt) < .075:
            continue
        # The bottom edge is less likely to be hidden by a score graphic.
        slope = tilt * .8
        bottom = np.median(low - slope * u)
        for tol in (.22, .115):
            ok = abs(low - slope * u - bottom) < max(2., tol * size)
            if ok.sum() < .45 * cw:
                break
            slope, bottom = _line(u, low, ok)
        if ok.sum() < .45 * cw or not .42 < slope / tilt < 1.45 or not .07 < abs(slope) < .45:
            continue
        thick = bottom - np.median((up - slope * u)[ok]) + 1.
        if not .69 * size < thick < 1.55 * size:
            continue
        if not 1.05 < (rail[x + cw // 2] - bottom) / size < 2.6:
            continue
        aligned = ok & (abs(up - slope * u - bottom + thick) < .16 * size)
        if aligned.mean() < .37:
            continue
        yield Panel(x + 1., x + cw + 1., bottom + .5, slope, thick)


def _snap(gray, p, *, tracking=False):
    """Refine a candidate against both borders. Missing side edges at the
    edge of the screen are allowed, so a sign can pan in or out."""
    h, w = gray.shape
    pad = int(p.height * .65)
    x = np.arange(max(0, int(p.left) - pad), min(w, int(p.right) + pad))
    if len(x) < 9:
        return None
    mid = p.centre
    rad = int(max(3, min(9, p.height * .23)))
    i = np.rint(p.base(x)).astype(int)[None] + np.arange(-rad, rad + 1)[:, None]
    v = gray[(i - 2).clip(0, h - 1), x].astype(np.int16)
    below = gray[(i + 2).clip(0, h - 1), x]
    strength = v - below - np.abs(np.arange(-rad, rad + 1))[:, None] * 3
    j = strength.argmax(0)
    a = np.arange(len(x))
    y = i[j, a].astype(float)
    good = (strength[j, a] > 19) & (v[j, a] > 96)
    fit = good & (x > p.left) & (x < p.right)
    if fit.sum() < max(.35 * (min(w, p.right) - max(0., p.left)), 9):
        return None
    slope, base = _line(x - mid, y, fit)
    if abs(slope - p.slope) > .09:
        return None
    # The printed area is less uniform than the two narrow margins. Match
    # both side edges across many rows to avoid following a logo stroke.
    base_y = base + slope * (x - mid)
    vertical = np.linspace(.07, .94, 14)[:, None]
    face = gray[np.rint(base_y - p.height * vertical).astype(int).clip(0, h - 1), x]
    coverage = (face > 102).mean(0)
    border = (face[[0, 1, -2, -1]] > 101).mean(0)
    edge = ((border > .48) | (coverage > .57)).astype(np.uint8)[None]
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((1, 8), np.uint8), anchor=(4, 0))
    edge = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))[0]
    if p.ink or (p.colour and tracking):
        # A jersey or a few bright seats may align with a margin. Require
        # support through the face as well before extending onto spectators.
        support = cv2.blur(coverage.astype(np.float32)[None], (7, 1))[0]
        edge[support < .42] = 0
    xx = x[edge > 0]
    if len(xx) < 12 or len(xx) < .62 * (xx[-1] - xx[0]):
        return None
    left, right = max(-.5, float(xx[0]) - 1.5), min(w - .5, float(xx[-1]) - .5)
    centre = (left + right) * .5
    if not p.colour:
        # Bridge adjacent groups of letters only when the top or bottom
        # paper margin actually continues. Smooth glass can also be bright.
        margin = np.maximum(face[1], face[-2]).astype(np.float32)
        paper = np.median(margin[(x > p.left) & (x < p.right)])
        close = np.abs(margin - paper) < 17
        support = cv2.blur(close.astype(np.float32)[None], (7, 1))[0] > .47
        ends = x[support & (edge > 0)]
        if len(ends) >= .64 * (right - left):
            left, right = max(left, float(ends[0]) - 1.), min(right, float(ends[-1]) + 1.)
            centre = (left + right) * .5
    if p.colour:
        # Team jerseys often share the sign's hue outside the glass. Never
        # grow the panel onto them based on a single saturated region.
        if not p.ink or left > 1:
            left = max(left, p.left - 4.)
        if not p.ink or right < w - 2:
            right = min(right, p.right + 4.)
        centre = (left + right) * .5
    return Panel(left, right, base + slope * (centre - mid), slope, p.height, p.colour, p.ink)


def _printed_face(gray, panel):
    """Crowd highlights can merge into a bright, sloped quadrilateral.

    Require a consistent printed margin and a real contrast step down to
    the glass beneath it before accepting the first observation.
    """
    x = np.arange(max(0, int(panel.left)), min(gray.shape[1], int(panel.right)))
    if len(x) < 12:
        return False
    offsets = np.array([-.9, -.12, .14]) * panel.height
    y = np.rint(panel.base(x)[None] + offsets[:, None]).astype(int)
    upper, lower, below = gray[y.clip(0, gray.shape[0] - 1), x].astype(np.float32)
    margin = np.maximum(upper, lower)
    deviation = np.median(np.abs(margin - np.median(margin)))
    if panel.colour:
        # A steep sign entering at the edge has only a fraction of its
        # width visible. Retain the margin and contrast requirements.
        clipped = panel.left <= 1 or panel.right >= gray.shape[1] - 2
        width = 1.2 if clipped and abs(panel.slope) > .14 else 1.65
        return (deviation < 17 and np.median(lower - below) > 42
                and np.mean(margin >= 110) > .75 and panel.right - panel.left > width * panel.height)
    return deviation < 8 and np.median(lower - below) > 27


def proposals(gray, g, scale, colour=False):
    xs = (np.arange(gray.shape[1]) + .5) / scale - .5 - g.x0
    grid = np.arange(g.width)
    rail = (np.interp(xs, grid, g.board_top) + .5) * scale - .5
    height = np.interp(xs, grid, g.kick_top - g.board_top) * scale
    for p in _proposals(gray, rail, height):
        # Horizontal scoreboard graphics can momentarily tilt while sliding
        # into position. Only start a track in the open area below them.
        if abs(p.slope) < .078 or p.y < .075 * gray.shape[0]:
            continue
        p.colour = colour
        fine = _snap(gray, p)
        if fine and fine.right - fine.left >= 1.18 * fine.height:
            yield fine



def _clock_edge(small, scale, left, right):
    w = small.shape[1] * scale
    if 0 < left < .04 * w and .22 * w < right < .25 * w:
        # Compact two-row clocks include padding in their protection box.
        # Only trim that padding at a strong continuous vertical rule,
        # retaining a small safety margin over the graphic itself.
        start = int(.18 * small.shape[1])
        roi = small[int(.06 * len(small)):int(.16 * len(small)), start:int(right / scale)]
        if len(roi) > 10:
            gradient = np.abs(np.diff(roi.astype(np.int16), axis=1)).max(2)
            rules = np.flatnonzero((gradient > 30).mean(0) > .49)
            if len(rules) >= 3:
                right = min(right, int((start + rules[-1] + 3) * scale))
    return right


def _low_panels(gray, masks, g, scale):
    """Shallow-angle signs have little tilt to distinguish them from TV graphics.
    Require a large uniform field, contrasting print, and a bottom edge that
    follows the local rail at the projected height of the glass.
    """
    xs = (np.arange(gray.shape[1]) + .5) / scale - .5 - g.x0
    grid = np.arange(g.width)
    rail = (np.interp(xs, grid, g.board_top) + .5) * scale - .5
    height = np.interp(xs, grid, g.kick_top - g.board_top) * scale
    top, bottom = rail - 2.28 * height, rail - .82 * height
    y0, y1 = max(0, int(top.min())), min(len(gray), int(bottom.max()))
    if y1 - y0 < 12:
        return
    row = np.arange(y0, y1)[:, None]
    area = ((row >= top) & (row <= bottom)).astype(np.uint8)
    for ink, mask in masks.items():
        face = cv2.bitwise_and(mask[y0:y1], area)
        face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
        face = cv2.morphologyEx(face, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        _, lbl, stats, _ = cv2.connectedComponentsWithStats(face)
        for j in np.flatnonzero((stats[:, 2] > 34) & (stats[:, 4] > 350)):
            if not j:
                continue
            x, y, w, h, n = map(int, stats[j])
            mid = x + w // 2
            z = height[mid]
            tilt = (rail[x + w - 1] - rail[x]) / w
            # A pan can start part way through the top of a panel. The
            # lower edge and rail still constrain its projected height.
            clipped = ink == 'blue' and y + y0 == 0
            if not (2.4 * z < w < 6.7 * z and (.55 if clipped else .72) * z < h < 2 * z
                    and .016 < abs(tilt) < .13):
                continue
            local = lbl[y:y + h, x:x + w] == j
            u = np.arange(w) - w * .5
            low = y + y0 + h - 1 - local[::-1].argmax(0)
            base = np.median(low - tilt * u)
            ok = abs(low - tilt * u - base) < .14 * z
            if ok.mean() < .62 or not 1.02 < (rail[mid] - base) / z < 1.52:
                continue
            slope, base = _line(u, low, ok)
            if abs(tilt - slope) > .045 or abs(slope) < .023:
                continue
            upper = local.argmax(0) + y + y0
            thick = np.median((base + slope * u - upper)[ok]) + 1.
            if clipped and .45 * z < thick < z:
                thick = z
            if not .73 * z < thick < 1.26 * z:
                continue
            p = Panel(x, x + w, base, slope, min(thick, z), True, ink)
            fine = _snap(mask, p)
            if fine is None or abs(fine.slope - tilt) > .05:
                continue
            cols = np.arange(x, x + w)
            rows = np.rint(fine.base(cols) - np.linspace(.06, .94, 14)[:, None] * thick).astype(int)
            if clipped:
                # Count visible print only. Repeating row zero would let
                # a single horizontal highlight masquerade as lettering.
                visible = rows >= 0
                cols = np.broadcast_to(cols, rows.shape)[visible]
                rows = rows[visible]
                if not len(rows):
                    continue
            rows = rows.clip(0, len(gray) - 1)
            print_area = gray[rows, cols] > 145
            if print_area.mean() > .037 and (mask[rows, cols] > 0).mean() > .53:
                yield fine


def _edge_plates(small, g, scale, boxes):
    """Recover blue fields cropped by the camera or split by an opaque score overlay.

    A narrow visible end lacks enough lettering to pass the standard proposal test.
    Require two parallel margins, a distinct uniform field and agreement with the
    rail projected from the ice. Leave graphics masked when painting.
    """
    h, w = small.shape[:2]
    band = min(h, int(scale * g.board_top.max()))
    if band < 13:
        return
    # Most frames have no cropped sign. Probe the ends and the strips
    # surrounding a scoreboard before computing connected components.
    def has_margin(area):
        if area.size == 0:
            return False
        blue, _, red = cv2.split(area)
        return cv2.countNonZero(cv2.compare(cv2.subtract(blue, red), 30, cv2.CMP_GT)) > 56

    nearby = has_margin(small[:band, :9]) or has_margin(small[:band, -9:])
    if not nearby:
        for left, top, right, bottom in boxes:
            a, b, c, e = (round(q * scale) for q in (left, top, right, bottom))
            if (has_margin(small[b:e, max(0, a - 15):a]) or has_margin(small[b:e, c:c + 15]) or
                    has_margin(small[e:e + 14, a:c])):
                nearby = True
                break
    if not nearby:
        return
    b, green, red = cv2.split(small[:band])
    blue = cv2.subtract(b, red)
    mask = cv2.inRange(blue, 26, 161) & cv2.inRange(cv2.subtract(b, green), 15, 91)
    mask &= cv2.inRange(small[:band], (53, 24, 8), (184, 121, 82))
    if cv2.countNonZero(mask) < 200:
        return
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 7), np.uint8), anchor=(3, 1))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    for i in np.flatnonzero((stats[:, 2] > 10) & (stats[:, 4] > 150)):
        if i == 0:
            continue
        x, y, length, height, n = map(int, stats[i])
        clipped = x < 5 or x + length >= w - 5
        near_clock = False
        for xl, yt, xr, yb in boxes:
            if x >= xr * scale + 10 or x + length <= xl * scale - 10:
                continue
            if y >= yb * scale + 14 or y + height <= yt * scale - 10:
                continue
            if x >= xl * scale and x + length <= xr * scale and y >= yt * scale and y + height <= yb * scale:
                clipped = near_clock = False
                break
            near_clock = True
        if not (clipped or near_clock):
            continue
        a = int(np.clip((x + .5) / scale - g.x0, 0, g.width - 1))
        c = int(np.clip((x + length - .5) / scale - g.x0, 0, g.width - 1))
        mid = (a + c) // 2
        z = (g.kick_top[mid] - g.board_top[mid]) * scale
        if not near_clock and length > z * 2.6:
            continue
        if c - a < .5 * length / scale or not .48 * z < length < 6.2 * z or not .72 * z < height < 3.2 * z:
            continue
        tilt = (g.board_top[c] - g.board_top[a]) / (c - a)
        if not .04 < abs(tilt) < .43:
            continue
        face = labels[y:y + height, x:x + length] == i
        u = np.arange(length) - (length - 1) * .5
        low = y + height - face[::-1].argmax(0)
        upper = face.argmax(0) + y + 1
        slope = tilt * .87
        base = np.median(low - u * slope)
        thick = np.median(low - upper)
        valid = (np.abs(low - u * slope - base) < .115 * z) & (np.abs(upper - u * slope - base + thick) < .125 * z)
        if valid.sum() < max(9, .57 * length) or not .74 * z < thick < 1.31 * z:
            continue
        if not 1.06 < (g.board_top[mid] * scale - base) / z < 2.06:
            continue
        pixels = np.rint(base + slope * u - np.linspace(-.12, 1.12, 14)[:, None] * thick).astype(int)
        if pixels.min() < 0 or pixels.max() >= band:
            continue
        yy = pixels[:, valid]
        xx = x + np.flatnonzero(valid)
        ink = mask[yy, xx] > 0
        if np.mean(ink[[0, -1]]) > .14 or np.mean(ink[[2, -3]]) < .68 or ink[2:-2].mean() < .61:
            continue
        colours = small[yy[2:-2], xx][ink[2:-2]]
        # Do not replace shallow cyan tracks. Their separate blue tracker
        # protects a channel watermark on the upper right.
        level = np.median(colours[:, 0])
        if abs(tilt) < .16 and level > 108:
            continue
        if np.mean(np.std(colours, axis=0)) > 12 or level < 61:
            continue
        # Weak backgrounds need actual printed strokes. On the exposed
        # sliver of a saturated panel only the two solid margins can remain.
        if level < 115 and (green[yy[3:-3], xx] > 120).mean() < .023:
            continue
        yield Panel(max(-.5, x - 1.), min(w - .5, x + length + .5), base - .5, slope, thick + 1., True)



def _join(detections):
    """An opaque word can divide a panel in two. Combine only aligned,
    overlapping pieces with the same upper and lower margins."""
    full = []
    for p in sorted(detections, key=lambda d: d.left):
        for q in full:
            if p.colour != q.colour or p.ink != q.ink or p.left > q.right + 1 or abs(p.slope - q.slope) > .065:
                continue
            if abs(p.height - q.height) > .22 * p.height or abs(q.base(p.centre) - p.y) > .14 * p.height:
                continue
            right = max(p.right, q.right)
            y0, y1 = q.base(q.left), p.base(right)
            q.slope = (y1 - y0) / (right - q.left)
            q.y, q.right = (y0 + y1) * .5, right
            q.height = max(p.height, q.height)
            break
        else:
            full.append(p)
    return sorted(full, key=lambda d: d.left - d.right)


def _predict(prev, gray, panel, dx, dy):
    # Track points inside the panel. Vertical camera motion at the corner is
    # often several pixels different from the translation at centre ice.
    if prev is None:
        return panel.moved(dx, dy)
    x = np.linspace(panel.left + 2., panel.right - 2., 11, dtype=np.float32)
    y = panel.base(x)[None] - np.linspace(.08, .94, 5, dtype=np.float32)[:, None] * panel.height
    pts = np.stack(np.broadcast_arrays(x, y), axis=-1).reshape(-1, 2).astype(np.float32)
    # Optical flow only needs a neighbourhood of the sign, not the ice.
    lo = np.maximum(np.floor(pts.min(0)).astype(int) - 32, 0)
    hi = np.minimum(np.ceil(pts.max(0)).astype(int) + 32, gray.shape[::-1])
    if np.any(hi - lo < 20):
        return panel.moved(dx, dy)
    roi = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    pts -= lo.astype(np.float32)
    to, valid, err = cv2.calcOpticalFlowPyrLK(prev[roi], gray[roi], pts, None, winSize=(11, 11), maxLevel=2,
                                             criteria=(3, 8, .03))
    good = valid[:, 0].astype(bool) & (err[:, 0] < 24)
    if good.sum() < 6:
        return panel.moved(dx, dy)
    dif = to[good] - pts[good]
    u, v = np.median(dif, axis=0)
    if abs(u) > .15 * gray.shape[1] or abs(v) > .1 * gray.shape[0]:
        return panel.moved(dx, dy)
    return panel.moved(float(u), float(v))


def _end_logo(mask, p, direction):
    """A pale full-height logo can divide the text from a narrow blue end.
    Require the strip to stop at the upper and lower glass boundaries.
    Measure once in panel heights so this edge cannot toggle during a pan.
    """
    edge = p.right if direction > 0 else p.left
    step = np.arange(-4, int(1.55 * p.height))
    x = round(edge) + direction * step
    if x.min() < 0 or x.max() >= mask.shape[1]:
        return 0.
    levels = np.array([-1.16, -.88, -.74, -.5, -.26, -.12, .16])
    y = np.rint(p.base(x) + p.height * levels[:, None]).astype(int)
    if y.min() < 0 or y.max() >= len(mask):
        return 0.
    face = mask[y, x] > 0
    if face[1:-1, :4].mean() < .65:
        return 0.
    stripe = (face[1:-1].sum(0) >= 4) & ~face[0] & ~face[-1]
    end = step[stripe & (step > .32 * p.height)]
    if len(end) < max(4, .21 * p.height) or end[-1] - end[0] + 1 > 1.3 * len(end):
        return 0.
    gap = (step > 2) & (step < end[0])
    if end[-1] > 1.4 * p.height or gap.sum() < 3 or face[1:-1, gap].mean() > .22:
        return 0.
    return float((end[-1] + 2) / p.height)


@dataclass
class _Track:
    panel: Panel
    age: int = 1
    gaps: int = 0
    plate: tuple[np.ndarray, float, float] | None = None
    camera: np.ndarray | None = None
    ends: tuple[float, float] = (0., 0.)
    open_alpha: np.ndarray | None = None


def _entering_end(chroma, panel, right):
    h, w = chroma.shape
    if right > w - 4 or right - panel.left > panel.height * 5.5:
        return right
    x = np.arange(round(right) - 4, min(w, round(right + panel.height * .58)))
    if len(x) < 8 or x[0] < 0:
        return right
    levels = np.array([-.11, .1, .19, .80, .9, 1.11])
    y = np.rint(panel.base(x) - levels[:, None] * panel.height).astype(int)
    if y.min() < 0 or y.max() >= h:
        return right
    saturated = chroma[y, x] > 127
    ends = saturated[1:3].any(0) & saturated[3:5].any(0)
    supported = ends & ~saturated[0] & ~saturated[5]
    if not supported[:5].any():
        return right
    gap = np.flatnonzero(np.convolve(supported, np.ones(4), 'valid') < 1)
    selected = np.flatnonzero(supported[:gap[0] if len(gap) else None])
    if selected.size < 6 or selected.size < .63 * selected[-1]:
        return right
    return max(right, float(x[selected[-1]]) - .5)


class GlassTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks = []
        self.index = 0
        self.previous = None

    def update(self, small, g, full_width, dx, dy, boxes=()):
        scale = small.shape[1] / full_width
        # Track at frame rate. Stagger fresh searches after the first
        # observation, and skip them on a nearly level rail.
        tick = self.index
        self.index += 1
        fresh = tick % 3 == 0
        if not self.tracks and (not fresh or np.ptp(g.board_top) * scale < 5):
            self.previous = None
            return []
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        for x0, y0, x1, y1 in boxes:
            gray[int(y0 * scale):int(y1 * scale), int(x0 * scale):int(x1 * scale)] = 0
        # Saturated glass signs can have the same luminance as spectators.
        # Track their margins in channel range instead, with identical camera
        # geometry and a separate, tighter check under the bottom edge.
        chroma = None
        if fresh or any(t.panel.colour for t in self.tracks):
            b, green, red = cv2.split(small)
            spread = cv2.max(cv2.max(b, green), red) - cv2.min(cv2.min(b, green), red)
            chroma = cv2.convertScaleAbs(spread, alpha=3.8)
            for x0, y0, x1, y1 in boxes:
                chroma[int(y0 * scale):int(y1 * scale), int(x0 * scale):int(x1 * scale)] = 0
        # The dark field can include a red logo. Green stays low on both.
        masks = {}
        if fresh or any(t.panel.ink == 'dark' for t in self.tracks):
            masks['dark'] = cv2.bitwise_and(cv2.inRange(small, (13, 8, 9), (72, 40, 205)), cv2.inRange(gray, 5, 100))
        if fresh or any(t.panel.ink == 'blue' for t in self.tracks):
            # Compressed navy signs retain a small blue excess even where
            # the luminance matches the glass. Require print and both
            # margins in _low_panels and _printed_face before starting.
            masks['blue'] = cv2.inRange(cv2.subtract(b, red), 21, 255)
            for x0, y0, x1, y1 in boxes:
                end = _clock_edge(small, 1 / scale, x0, x1)
                masks['blue'][int(y0 * scale):int(y1 * scale), int(x0 * scale):int(end * scale)] = 0

        def signal(panel):
            return masks[panel.ink] if panel.ink else chroma if panel.colour else gray

        detections = []
        if fresh:
            detections = list(proposals(gray, g, scale))
            detections.extend(proposals(chroma, g, scale, colour=True))
            detections.extend(_low_panels(gray, masks, g, scale))
            detections = _join(detections)
        edges = list(_edge_plates(small, g, scale, boxes)) if chroma is not None else []
        for edge in edges:
            detections = [d for d in detections if d.ink or abs(d.centre - edge.centre) > 2 * edge.height]
        tracks = []
        for t in self.tracks:
            pred = _predict(self.previous, gray, t.panel, dx * scale, dy * scale)
            if pred.colour and not pred.ink:
                edge = min(edges, key=lambda e: abs(e.centre - pred.centre), default=None)
                if (edge is not None and abs(edge.centre - pred.centre) < 2.3 * pred.height
                        and abs(edge.y - pred.base(edge.centre)) < .27 * pred.height
                        and abs(edge.slope - pred.slope) < .085):
                    edges.remove(edge)
                    t.age += 1
                    t.gaps = 0
                    if abs(pred.height - edge.height) < .18 * edge.height:
                        edge.height = .68 * pred.height + .32 * edge.height
                        edge.slope = .64 * pred.slope + .36 * edge.slope
                        edge.y = .48 * pred.base(edge.centre) + .52 * edge.y
                    t.panel = edge
                    tracks.append(t)
                    continue
            if pred.right < 3 or pred.left > gray.shape[1] - 3:
                continue
            j = int(np.clip(pred.centre / scale - g.x0, 0, g.width - 1))
            distance = (g.board_top[j] * scale - pred.y) / pred.height
            if distance < (.84 if pred.ink else .99) or distance > 3.25:
                continue
            candidates = (d for d in detections if d.colour == pred.colour and d.ink == pred.ink)
            match = min(candidates, key=lambda d: abs(d.centre - pred.centre), default=None)
            if match and (abs(match.centre - pred.centre) > 1.55 * pred.height or
                          abs(match.y - pred.base(match.centre)) > .38 * pred.height):
                match = None
            if match:
                detections.remove(match)
            hit = _snap(signal(pred), pred, tracking=True)
            obs = hit if hit is not None else match
            if obs is None:
                t.gaps += 1
                if t.gaps > 4 or t.age < 3:
                    continue
                t.panel = pred
            else:
                t.gaps = 0
                t.age += 1
                z = pred.height
                if match is not None:
                    z += .23 * np.clip(match.height - z, -.15 * z, .15 * z)
                # Reject growth onto spectators and smooth smaller edge noise.
                dl, dr = obs.left - pred.left, obs.right - pred.right
                left = pred.left + .32 * np.clip(dl, -.23 * z, .23 * z)
                right = pred.right + .32 * np.clip(dr, -.23 * z, .23 * z)
                # A panel entering at frame right can move farther per
                # frame than the normal edge smoother can accommodate.
                entering = pred.ink and t.panel.right > gray.shape[1] - 3
                if entering or pred.right > gray.shape[1] - 5 or obs.right >= gray.shape[1] - 2:
                    right = obs.right
                # A flash of paper at the frame boundary can join a sign
                # still well inside the picture. Only release the smoother
                # after its predicted edge reaches the border.
                if pred.left < 5 or (obs.left < 2 and (pred.ink or pred.left < .43 * z)):
                    left = obs.left
                if pred.colour and not pred.ink and right > gray.shape[1] * .52:
                    # A narrow coloured panel entering from frame right can
                    # outgrow the conservative side smoother. Follow it only
                    # where both painted margins continue together.
                    right = _entering_end(chroma, pred, right)
                mid = (left + right) * .5
                y = .53 * pred.base(mid) + .47 * obs.base(mid)
                t.panel = Panel(left, right, y, .8 * pred.slope + .2 * obs.slope, z, pred.colour, pred.ink)
            tracks.append(t)
        for d in detections:
            if _printed_face(signal(d), d) and not any(
                    abs(d.centre - t.panel.centre) < 3 * d.height for t in tracks):
                t = _Track(d)
                if d.colour and d.ink != 'dark':
                    t.ends = (_end_logo(masks['blue'], d, -1), _end_logo(masks['blue'], d, 1))
                tracks.append(t)
        for edge in edges:
            if not any(abs(t.panel.centre - edge.centre) < 2 * edge.height for t in tracks):
                tracks.append(_Track(edge))
        self.tracks = tracks
        self.previous = gray
        return [t for t in tracks if t.age >= 3]




def _crossing(track, small, tx, rows, previous):
    # Register the face plus some glass below it. A stick or helmet entering
    # from the ice must cross the lower edge and differ from the stationary
    # sign. Use a 3x3 tolerance for lettering that shifts by a fraction of a pixel.
    p = track.panel
    border = max(4, rows // 4)
    v = (np.arange(rows + border, dtype=np.float32)[:, None] + .5) / rows
    cy = p.base(tx).astype(np.float32) + float(p.height) * (v - 1)
    cx = np.broadcast_to(tx, cy.shape).copy()
    face = cv2.remap(small, cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    current = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    occluded = None
    if previous and track.camera is not None:
        reference = track.camera
        dark = cv2.subtract(cv2.erode(reference, None), current)
        bright = cv2.subtract(current, cv2.dilate(reference, None))
        changed = cv2.max(dark, bright)
        if np.count_nonzero(changed[-3:] > 33) >= 3:
            moving = ((changed > 24) & ((current < 38) | (current > 173))).astype(np.uint8)
            closed = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
            _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
            on = (stats[:, 1] < rows - 2) & (stats[:, 1] + stats[:, 3] >= len(current) - 1)
            on &= (stats[:, 2] < .45 * len(tx)) & (stats[:, 4] > 10)
            on[0] = False
            if on.any():
                occluded = cv2.dilate(on[labels].astype(np.uint8), None)
                cv2.copyTo(reference, occluded, current)
        current = cv2.addWeighted(reference, .74, current, .26, 0)
    track.camera = current
    return occluded


def _glass_texture(track, small, start, end, x, z, alpha):
    # The unprinted glass below the sign contains reflections and uprights.
    # Accumulate a small image in panel coordinates to keep sharp detail
    # stationary through a pan without resampling a previous render.
    p = track.panel
    height, width = float(p.height), max(1., end - start)
    prev = track.plate
    if prev is not None:
        old, old_width, old_height = prev
        # An entering panel can change width rapidly at the frame boundary.
        if abs(width / old_width - 1) > .025 or abs(height / old_height - 1) > .08:
            prev = None
    if prev is None:
        cols, rows = max(12, round(1.45 * width)), max(10, round(1.45 * height))
    else:
        rows, cols = old.shape[:2]
    tx = start + (np.arange(cols, dtype=np.float32) + .5) * (width / cols)
    tv = (np.arange(rows, dtype=np.float32)[:, None] + .5) / rows
    ty = p.base(tx).astype(np.float32) + height * (.17 + .73 * tv)
    sx = np.broadcast_to(tx, ty.shape).copy()
    texture = cv2.remap(small, sx, ty, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    occluded = _crossing(track, small, tx, rows, prev is not None)
    if prev is not None:
        if occluded is not None:
            # Do not stamp a second copy of a moving object into the fill.
            columns = cv2.dilate(occluded.max(0)[None], np.ones((1, 11), np.uint8))[0].astype(bool)
            texture[:, columns] = old[:, columns]
        texture = cv2.addWeighted(old, .71, texture, .29, 0)
    track.plate = texture, width, height
    low = cv2.GaussianBlur(texture, (5, 5), 1.25)
    sharp = cv2.addWeighted(texture, 1.25, low, -.25, 0)
    content = cv2.addWeighted(sharp, .9, cv2.blur(texture, (15, 15)), .1, 0)
    px = np.broadcast_to((x - start) * (cols / width) - .5, z.shape).copy()
    py = z * rows - .5
    patch = cv2.remap(content, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if occluded is not None:
        alpha[cv2.remap(occluded, px, py, cv2.INTER_NEAREST) > 0] = 0
    return patch




def _curved_tip(small, right, bottom):
    # A coloured rim sometimes turns upward before it reaches the edge
    # of the protected rectangle. Follow it only when it is strong and
    # continuous over the entire turn, leaving extra pixels at the join.
    depth = round(.038 * len(small))
    width = round(.065 * small.shape[1])
    if depth < 8 or bottom < depth or right < width:
        return None
    b, g, r = cv2.split(small[bottom - depth:bottom, right - width:right])
    rim = (cv2.subtract(g, b) > 48) & (g > 93) & (r > g)
    if np.min(rim.sum(1)) < 2:
        return None
    gap = rim[:, ::-1].argmax(1)
    if gap[-1] - gap[0] < .09 * width or np.ptp(gap) > .46 * width:
        return None
    if np.any(np.diff(gap) < -1) or np.max(gap) > .63 * width:
        return None
    return right - gap + 2


def _paper_extension(small, panel):
    # A rapid zoom can enlarge the panel before the next unobstructed
    # estimate of its height. Follow a bright, continuous top margin
    # for up to a few pixels while the lower edge stays registered.
    x = np.arange(max(0, int(panel.left) + 1), min(int(panel.right), small.shape[1]))
    if len(x) < 20:
        return 0.
    radius = max(2, min(5, round(panel.height * .16)))
    y = np.rint(panel.base(x) - panel.height).astype(int) + np.arange(-radius, 2)[:, None]
    paper = small[y.clip(0, len(small) - 1), x].min(2) > 124
    above = np.mean(paper[:-1] & paper[1:], axis=1)
    return float(np.clip((above - .35) * 3.3, 0., 1.).sum())


def panel_patch(small, track, scale, boxes):
    """Reconstruct the glass from the unprinted band immediately below it.
    Keep all sampling on the glass side of the rail and feather the join."""
    track.open_alpha = None
    panel = track.panel
    height = float(panel.height)
    start = float(panel.left - track.ends[0] * height)
    end = float(panel.right + track.ends[1] * height)
    x0 = int(max(0, np.floor((start - 6) * scale)))
    x1 = int(min(small.shape[1] * scale, np.ceil((end + 6) * scale)))
    if x1 <= x0:
        return None
    x = (np.arange(x0, x1, dtype=np.float32) + .5) / scale - .5
    lower = panel.base(x).astype(np.float32)
    y0 = max(0, int((lower.min() - height - 5) * scale))
    y1 = min(int(small.shape[0] * scale), int((lower.max() + 5) * scale))
    if y1 <= y0:
        return None
    y = (np.arange(y0, y1, dtype=np.float32)[:, None] + .5) / scale - .5
    z = (y - lower[None]) / height + 1
    inset = np.minimum(x - start, end - x)
    top_dist = np.minimum(z, 1 - z) * height
    if not panel.colour and not panel.ink:
        top_dist = np.minimum(z * height + _paper_extension(small, panel), (1 - z) * height)
    fade = np.minimum(inset[None], top_dist)
    alpha = np.clip((fade + 3.6) / 3.7, 0, 1)
    alpha *= alpha * (3 - 2 * alpha)
    alpha *= min(1., max(0., (track.age - 2) / 8))
    if panel.ink == 'blue':
        # A white channel watermark may overlap the sign's upper margin.
        watermark = (x[None] > .84 * small.shape[1]) & (y < .098 * len(small))
        alpha[watermark] = 0
    for left, t, right, b in boxes:
        # Extended score strips often have a central badge lower than
        # the two side wings. Estimate the actual lower rule on each wing.
        w = small.shape[1] * scale
        tip = None
        if panel.ink == 'blue' and x0 < right:
            right = _clock_edge(small, scale, left, right)
        if right - left > .64 * w and (x0 > .56 * w or x1 < .44 * w):
            yc = int(b / scale)
            roi = small[max(0, yc - 10):yc, int(.24 * small.shape[1]):int(.76 * small.shape[1])]
            if len(roi) > 2:
                gradient = np.abs(np.diff(roi.astype(np.int16), axis=0)).max(2)
                support = (gradient > 25).mean(1)
                peaks = np.flatnonzero(support > .38)
                if len(peaks):
                    b = int((yc - len(roi) + peaks[-1] + 2) * scale)
                    # A bright sign can show through a one-row gap when the
                    # scoreboard's lower rule aliases. A strong, continuous
                    # line gives its true position. Leave the central team
                    # badges and their extra border under the original guard.
                    rules = np.flatnonzero(support > .78)
                    if not panel.colour and not panel.ink and len(rules) and peaks[-1] - rules[-1] <= 1:
                        centre = (x >= .395 * small.shape[1]) & (x < .605 * small.shape[1])
                        alpha[max(0, t - y0):max(0, b - y0), centre] = 0.
                        row = yc - len(roi) + rules[-1] + 1
                        b = int(row * scale)
                        if x1 > right - .05 * w:
                            tip = _curved_tip(small, int(right / scale), row)
        if tip is not None:
            a = max(t, y0, int((row - len(tip)) * scale))
            subset = alpha[a - y0:max(0, b - y0)]
            j = (np.arange(a, a + len(subset)) / scale).astype(int) - row + len(tip)
            subset[x[None] < tip[j.clip(0, len(tip) - 1), None]] = 0.
            b = a
        alpha[max(0, t - y0):max(0, b - y0), max(0, left - x0):max(0, right - x0)] = 0.
    if not alpha.any():
        return None
    patch = _glass_texture(track, small, start, end, x, z, alpha)
    alpha = alpha.astype(np.float32, copy=False)
    if track.age <= 10:
        track.open_alpha = alpha
    return x0, y0, patch, alpha


def paint(frame, patches, rgb=False):
    """Composite local patches on CPU BGR or CUDA RGB without a frame download."""
    for x, y, patch, a in patches:
        dst = frame[y:y + len(patch), x:x + patch.shape[1]]
        if rgb:
            import torch
            fg = torch.as_tensor(patch[:, :, ::-1].copy(), device=frame.device, dtype=torch.float32)
            alpha = torch.as_tensor(a, device=frame.device)[..., None]
            dst.copy_((torch.lerp(dst.float(), fg, alpha) + .5).to(torch.uint8))
        else:
            alpha = a[..., None]
            dst[:] = (alpha * patch + (1 - alpha) * dst + .5).astype(np.uint8)



