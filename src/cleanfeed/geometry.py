"""Board geometry from the yellow kick plate.

The far boards in a wide hockey shot are a band bounded below by the yellow kick plate and above by
the board top (glass / cap rail). The kick plate is the most distinctive, physically fixed structure
in the frame, and ads are never drawn over it, so it gives two things at once:
  * the bottom edge of the board face (top edge of the kick plate), and
  * an occlusion signal: where the kick plate should be but is not yellow, something stands in front.

All detection runs on a downscaled copy (``det_width`` columns); curves are returned in full-res
coordinates as one float y per full-res column.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .goldcap import gold_cap
from .painted_cap import follow_cap

# OpenCV HSV (H 0..180). Kick-plate yellow in broadcast footage sits around H 20-30.
YELLOW_LO = (14, 80, 100)
YELLOW_HI = (40, 255, 255)


@dataclass
class BoardGeometry:
    x0: int                  # first full-res column covered by the board band
    x1: int                  # one past the last column
    kick_top: np.ndarray     # (x1-x0,) float: y of the kick plate's top edge = bottom of board face
    kick_bottom: np.ndarray  # (x1-x0,) float: y of the kick plate's bottom edge
    board_top: np.ndarray    # (x1-x0,) float: y of the top of the board face
    evidence: np.ndarray     # (x1-x0,) bool: kick plate directly visible in this column
    confidence: float        # 0..1

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    def band_mask(self, shape: tuple[int, int], pad_top: float = 0.0, pad_bottom: float = 0.0) -> np.ndarray:
        """uint8 0/255 mask of the board face (between board_top and kick_top) in full-res coords."""
        h, w = shape
        mask = np.zeros((h, w), np.uint8)
        if self.width <= 0:
            return mask
        top_all = self.board_top - pad_top
        bot_all = self.kick_top + pad_bottom
        for c0 in range(0, self.width, 64):
            c1 = min(self.width, c0 + 64)
            top, bot = top_all[None, c0:c1], bot_all[None, c0:c1]
            y_lo = int(max(0, np.floor(top.min())))
            y_hi = int(min(h, np.ceil(bot.max()) + 1))
            if y_hi <= y_lo:
                continue
            ys = np.arange(y_lo, y_hi, dtype=np.float64)[:, None]
            # a pixel belongs to the band if any part of it is covered (matches render's alpha > 0)
            inside = (ys + 0.5 > top) & (ys - 0.5 < bot)
            mask[y_lo:y_hi, self.x0 + c0:self.x0 + c1] = inside.astype(np.uint8) * 255
        return mask

    def shifted(self, dx: float, dy: float, scale: float = 1.0, cx: float = 0.0, cy: float = 0.0,
                width: int | None = None) -> BoardGeometry:
        """Geometry under a similarity motion x' = cx + s(x-cx) + dx, y' = cy + s(y-cy) + dy."""
        xs = np.arange(self.x0, self.x1, dtype=np.float64)
        nx = cx + scale * (xs - cx) + dx
        def tf(y: np.ndarray) -> np.ndarray:
            return cy + scale * (y - cy) + dy
        new_x0 = int(np.ceil(nx[0])) if len(nx) else 0
        new_x1 = int(np.floor(nx[-1])) + 1 if len(nx) else 0
        if width is not None:
            new_x0, new_x1 = max(new_x0, 0), min(new_x1, width)
        if new_x1 - new_x0 < 2:
            return BoardGeometry(0, 0, *(np.zeros(0),) * 3, np.zeros(0, bool), 0.0)
        grid = np.arange(new_x0, new_x1, dtype=np.float64)
        def rs(y: np.ndarray) -> np.ndarray:
            return np.interp(grid, nx, tf(y))
        ev = np.interp(grid, nx, self.evidence.astype(np.float64)) > 0.5
        return BoardGeometry(new_x0, new_x1, rs(self.kick_top), rs(self.kick_bottom), rs(self.board_top),
                             ev, self.confidence)


def yellow_mask(frame_small_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_small_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)


@lru_cache(maxsize=32)
def _kernel(sigma: float) -> np.ndarray:
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


def _pad_edges(y: np.ndarray, r: int) -> np.ndarray:
    if not r:
        return y
    padded = np.empty(len(y) + 2 * r, dtype=y.dtype)
    padded[:r], padded[r:-r], padded[-r:] = y[0], y, y[-1]
    return padded


def _smooth1d(y: np.ndarray, sigma: float) -> np.ndarray:
    if len(y) < 3 or sigma <= 0:
        return y
    k = _kernel(sigma)
    pad = _pad_edges(y, len(k) // 2)
    return np.convolve(pad, k, mode="valid")


def _centre(values: np.ndarray):
    """Median of nonempty, finite 1D floating-point rail samples."""
    mid = len(values) // 2
    if len(values) % 2:
        return np.partition(values, mid)[mid]
    ordered = np.partition(values, (mid - 1, mid))
    return .5 * (ordered[mid - 1] + ordered[mid])


def _median1d(y: np.ndarray, k: int) -> np.ndarray:
    if len(y) < k:
        return y
    r = k // 2
    pad = _pad_edges(y, r)
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    # All production windows are odd and finite, so only their central
    # order statistic is needed. Never partition overlapping views in place.
    if k % 2 == 0:
        return np.median(win, axis=1)
    return np.partition(win, r, axis=1)[:, r].copy()


def detect_kickplate(small: np.ndarray, min_width_frac: float = 0.026, *,
                     search: np.ndarray | None = None) -> dict | None:
    """Find the kick-plate curve in a downscaled frame.

    Returns per-column arrays (in small-frame coords) for the chain of thin, long yellow components
    that best forms one continuous curve, or None when no plausible kick plate exists.
    """
    h, w = small.shape[:2]
    ym = yellow_mask(small)
    if search is not None:
        ym = cv2.bitwise_and(ym, search)
    ym = cv2.morphologyEx(ym, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    # Ignore rows containing no yellow above/below the mask. Preserve the
    # two-row blocks used for label ordering, including equal-width ties.
    _, first, _, span = cv2.boundingRect(ym)
    if not span:
        return None
    y_start = first & ~1
    patch = ym[y_start:first + span]
    # With eight-way connectivity, a 2x2 block can introduce at most
    # one label. Use a narrow label buffer only when even that bound fits.
    cap = ((len(patch) + 1) // 2) * ((w + 1) // 2)
    dtype = cv2.CV_16U if cap < 65535 else cv2.CV_32S
    _, labels, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8, ltype=dtype)
    stats[:, cv2.CC_STAT_TOP] += y_start
    cands = []
    bases = {}
    lower = np.full(w, -h)
    for i in np.flatnonzero(stats[1:, cv2.CC_STAT_WIDTH] >= min_width_frac * w) + 1:
        x, y, cw, ch, area = stats[i]
        thickness = area / cw
        if thickness > 0.075 * h or thickness < 1.0:
            continue
        # Reject score graphics, jerseys and isolated yellow ink without ice below.
        local = labels[y - y_start:y - y_start + ch, x:x + cw] == i
        xx = np.arange(0, cw, 4)
        base = y + ch - 1 - np.argmax(local[::-1], axis=0)
        sy = base[::4] + max(2, round(min(thickness, .018 * h) * 1.25))
        pixels = small[np.minimum(h - 1, sy), xx + x]
        ice = (sy < h) & (pixels.min(axis=1) >= 110) & (np.ptp(pixels, axis=1) <= 72)
        if np.count_nonzero(ice) / len(sy) < .28:
            continue
        bx = slice(x, x + cw)
        bases[i] = (bx, base, local)
        if cw >= .075 * w:
            lower[bx] = np.maximum(lower[bx], base)
    # Some rinks have a yellow cap and kick plate. A bench full of yellow
    # jerseys can make the cap the longest component. When another long strip
    # runs beneath it, keep the upper edge only as a possible cap reference.
    upper = np.full(w, np.nan)
    for i, (bx, base, _) in bases.items():
        # A large yellow centre-ice crest can lie beneath a perfectly good
        # kick plate. Only count a second strip at a plausible panel depth.
        depth = lower[bx] - base
        if np.count_nonzero((depth > .035 * h) & (depth < .22 * h)) / len(depth) > .42:
            upper[bx] = base
        else:
            cands.append(i)
    if not cands:
        return None

    # per-component, per-column top/bottom
    top = np.full(w, np.nan)
    bot = np.full(w, np.nan)
    # choose components greedily by width, accept if they don't overlap already-taken columns and
    # continue the curve (endpoint y close to the extrapolated chain)
    order = sorted(cands, key=lambda i: -stats[i][2])
    taken = np.zeros(w, bool)
    for idx, i in enumerate(order):
        # Every column of a connected component's bounding box contains
        # at least one pixel. Reuse its lower edge from the ice check.
        bx, rows_bot, comp = bases[i]
        rows_top = np.argmax(comp, axis=0) + stats[i, cv2.CC_STAT_TOP]
        if idx > 0:
            if np.count_nonzero(taken[bx]) / len(rows_bot) > 0.2:
                continue
            # continuity: compare with chain value at nearest taken column
            tc = np.where(taken)[0]
            nearest_gap = []
            for c, r in ((bx.start, rows_top[0]), (bx.stop - 1, rows_top[-1])):
                j = tc[np.argmin(np.abs(tc - c))]
                nearest_gap.append((abs(j - c), abs(top[j] - r)))
            gap_x, gap_y = min(nearest_gap)
            if gap_y > 0.08 * h + 0.25 * gap_x:
                continue
        if idx and taken[bx].any():
            free = ~taken[bx]
            np.copyto(top[bx], rows_top, where=free)
            np.copyto(bot[bx], rows_bot, where=free)
        else:
            top[bx] = rows_top
            bot[bx] = rows_bot
        taken[bx] = True

    valid = ~np.isnan(top)
    xs = np.where(valid)[0]
    if len(xs) < min_width_frac * w or np.max(np.diff(xs), initial=0) > .24 * w:
        return None
    # Don't let a yellow panel merged with the kick plate drag the whole
    # height fit upwards. Its lower edge is still usable.
    thickness = bot[xs] - top[xs] + 1
    # Thickness is an integer count of scan lines. The two ranks
    # bracketing the 35th percentile suffice for linear interpolation.
    rank = (len(thickness) - 1) * .35
    low = int(rank)
    high = min(low + 1, len(thickness) - 1)
    pair = np.partition(thickness, (low, high))
    a, b, t = pair[low], pair[high], rank - low
    typical = a + (b - a) * t if t < .5 else b - (b - a) * (1 - t)
    if typical > h * .036:
        return None
    good = (thickness <= 1.75 * typical + 1) & (thickness >= .5 * typical)
    if good.sum() < 8:
        return None
    bad = xs[~good]
    if len(bad):
        expected = np.interp(bad, xs[good], _median1d(thickness[good], 19))
        # A yellow jersey can merge with the strip and pull both edges
        # downwards. Repair only short gaps with evidence on both sides.
        left = np.searchsorted(xs[good], bad).clip(1, good.sum() - 1)
        near = xs[good][left] - xs[good][left - 1] < .12 * w
        inside = (bad > xs[good][0]) & (bad < xs[good][-1])
        bottom = np.interp(bad, xs[good], bot[xs[good]])
        jersey = inside & near & (np.abs(bot[bad] - bottom) > .45 * typical)
        bot[bad[jersey]] = bottom[jersey]
        top[bad] = bot[bad] + 1 - expected
    x0, x1 = xs[0], xs[-1] + 1
    evidence = valid[x0:x1].copy()
    if len(xs) == x1 - x0:
        t, b = top[x0:x1], bot[x0:x1]
    else:
        grid = np.arange(x0, x1)
        t = np.interp(grid, xs, top[xs])
        b = np.interp(grid, xs, bot[xs])
    # robustify: occluders sitting on the kick plate shift its visible top downward; median then smooth
    t = _smooth1d(_median1d(t, 7), 2.8)
    b = _smooth1d(_median1d(b, 7), 2.8)
    # A yellow panel can touch the plate or leave a one-pixel gap.
    # If it wins the component search, its letters can move the fitted
    # board into the crowd. Recheck a level run only when there is strong
    # yellow evidence *both* on the true lower edge and far above it.
    if search is None and x1 - x0 >= .65 * w and np.ptp(t) > .012 * h:
        centre = int(round(float(_centre(t))))
        depth = max(2, round(float(typical)))
        level = np.abs(t - centre) <= .006 * h
        if level.mean() > .60 and centre > depth * 2 and centre + depth <= h:
            block = ym[centre - 2 * depth:centre + depth:2] > 0
            tall = block.mean(0) > .76
            if tall.sum() > .075 * w and cv2.blur(tall[None].astype(np.uint8) * 255,
                                                  (max(5, int(.08 * w)), 1)).max() > 200:
                keep = np.zeros_like(ym)
                keep[centre - 1:centre + depth + 3] = 255
                retry = detect_kickplate(small, min_width_frac, search=keep)
                if (retry is not None and len(retry["top"]) >= .95 * len(t)
                        and retry["evidence"].mean() > .65
                        and np.abs(retry["bottom"] - _centre(b)).mean() < .45 * depth):
                    retry["merged"] = tall[retry["x0"]:retry["x1"]]
                    return retry
    return {"x0": int(x0), "x1": int(x1), "top": t, "bottom": np.maximum(b, t + 1), "evidence": evidence,
            "mask": ym, "upper": upper[x0:x1]}


def robust_polyfit(x: np.ndarray, y: np.ndarray, deg: int, iters: int = 4, w0: np.ndarray | None = None
                   ) -> np.ndarray:
    """Huber-IRLS polynomial fit; returns fitted values at x."""
    xn = (x - x.mean()) / max(1e-6, x.std())
    return _reweight(xn, np.vander(xn, deg + 1), y, iters, w0)


@lru_cache(maxsize=32)
def _column_basis(n: int, degree: int):
    """The regular column coordinates are shared by consecutive pictures."""
    x = np.arange(n, dtype=np.float64)
    xn = (x - x.mean()) / max(1e-6, x.std())
    basis = np.vander(xn, degree + 1)
    xn.flags.writeable = basis.flags.writeable = False
    return xn, basis


def _reweight(xn, basis, y, iters, w0):
    deg = basis.shape[1] - 1
    w = np.ones_like(y) if w0 is None else w0.astype(np.float64)
    support = None if w0 is None else w0 > 0
    cutoff = len(xn) * np.finfo(xn.dtype).eps
    fit = None
    for iteration in range(iters):
        if w.sum() < deg + 2:
            break
        weights = np.sqrt(w)
        design = basis * weights[:, None]
        scale = np.sqrt((design * design).sum(axis=0))
        design /= scale
        c = np.linalg.lstsq(design, y * weights, rcond=cutoff)[0] / scale
        if deg and xn.dtype == np.float64:
            # Horner evaluation with one reusable buffer.
            fit = c[0] * xn + c[1]
            for a in c[2:]:
                fit *= xn
                fit += a
        else:
            fit = np.polyval(c, xn)
        if iteration + 1 == iters:
            break
        r = y - fit
        s = 1.4826 * _centre(np.abs(r[w > 0])) + 1e-6
        k = 1.5 * s
        hub = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
        w = hub if w0 is None else hub * support
    return fit if fit is not None else np.full_like(y, np.median(y))


def kick_thickness(kp: dict) -> np.ndarray:
    """Smooth per-column kick-plate thickness (small px) from evidence columns (cached in kp)."""
    if "thick" in kp:
        return kp["thick"]
    kp["thick"] = _kick_thickness(kp)
    return kp["thick"]


def _kick_thickness(kp: dict) -> np.ndarray:
    meas = kp["bottom"] - kp["top"] + 1
    ev = kp["evidence"]
    if ev.sum() < 8:
        return np.full_like(meas, max(1.5, float(_centre(meas))))
    deg = 3 if len(meas) > 60 else 1
    fit = _reweight(*_column_basis(len(meas), deg), meas.astype(np.float64, copy=False), 4, ev)
    return np.maximum(fit, 1.5)


def estimate_board_height(small: np.ndarray, kp: dict, r_min: float = 0.8, r_max: float = 6.0) -> np.ndarray:
    """Per-column board-face height above the kick plate (small-frame px).

    Board face and kick plate are adjacent on the same vertical surface, so (board height / kick
    plate height) is locally perspective-invariant. Sample the vertical luminance gradient in that
    ratio coordinate across all columns: the board top is the one dark(glass)->bright(board) step
    that lines up at the same ratio everywhere, while ad lettering edges scatter. Pick the peak of
    the column-median profile, then refine per column near it and fit a smooth curve.
    """
    h = small.shape[0]
    x0, x1 = kp["x0"], kp["x1"]
    top = kp["top"]
    thick = kick_thickness(kp)
    rs = np.linspace(r_min, r_max, 105)

    # Only the rows between the two extreme ratios are sampled. Include
    # one extra row for interpolation and two for the blur/derivative.
    lo = max(0, int(np.floor((top - max(r_min, r_max) * thick).min())) - 2)
    hi = min(h, int(np.ceil((top - min(r_min, r_max) * thick).max())) + 4)
    if hi <= lo + 3:
        lo, hi = 0, h
    gray = cv2.cvtColor(small[lo:hi], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    dy = np.zeros_like(gray)
    dy[1:-1] = gray[2:] - gray[:-2]

    def sample(ratios, indices):
        ys = top[indices] - ratios[:, None] * thick[indices]
        valid = ys >= 0
        np.clip(ys, 0, h - 1.001, out=ys)
        base = ys.astype(np.intp)
        ys -= base
        # Flatten the two adjacent pixel lookups and reuse fractional
        # coordinates without quantizing the subpixel interpolation.
        base *= dy.shape[1]
        base += indices + (x0 - lo * dy.shape[1])
        flat = dy.ravel()
        return flat[base] * (1 - ys) + flat[base + dy.shape[1]] * ys, valid

    # Interpolate only columns that vote. Refine every column afterward
    # using just the ratio band selected by the consensus.
    xs = np.arange(x1 - x0)
    ev = kp["evidence"]
    voters = np.flatnonzero(ev)[::3] if ev.sum() >= 8 else xs[::3]
    cols, valid = sample(rs, voters)
    cols[~valid] = 0.
    prof = np.median(cols, axis=1, overwrite_input=True)
    prof[valid.mean(axis=1) < 0.5] = -1e9
    prof_s = _smooth1d(prof, 1.0)
    k = int(np.argmax(prof_s))
    r_star = float(rs[k])
    self_conf = float(prof_s[k])
    # per-column refinement within +-20% of r_star
    band = np.abs(rs - r_star) <= 0.2 * r_star
    ratios = rs[band]
    sub, valid = sample(ratios, xs)
    sub[~valid] = -1e9
    kk = np.argmax(sub, axis=0)
    strength = sub[kk, xs]
    r_col = ratios[kk]
    good = strength > max(6.0, 0.5 * self_conf)
    if good.sum() >= 8:
        r_fit = _reweight(*_column_basis(len(xs), 2), r_col, 4, good)
        r_fit = np.clip(r_fit, 0.85 * r_star, 1.15 * r_star)
    else:
        r_fit = np.full(len(xs), r_star)
    kp["board_ratio"] = r_star
    kp["board_edge_strength"] = self_conf
    return r_fit * thick


def _snap_rail(small: np.ndarray, kp: dict, height: np.ndarray) -> np.ndarray:
    """Align the cap rail locally, following perspective around the corners.

    Accumulate edge votes relative to the predicted curve, not horizontal
    image rows. A player or the top of a letter has much less support along
    the rail than the long boundary between the glass and the white panel.
    """
    y = kp["top"] - height
    x = np.arange(kp["x0"], kp["x1"])
    median_h = _centre(height)
    extent = max(3, int(median_h * .23))
    offsets = np.arange(-extent, extent + 1, dtype=np.float32)[:, None]
    rows = y[None].astype(np.float32) + offsets - .5
    lo = max(0, int(np.floor(rows.min())) - 1)
    hi = min(len(small), int(np.ceil(rows.max())) + 2)
    if hi <= lo + 1:
        lo, hi = 0, len(small)
    gray = cv2.cvtColor(small[lo:hi], cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge = np.diff(gray, axis=0).clip(0, 110)
    votes = cv2.remap(edge, np.broadcast_to(x, rows.shape).astype(np.float32), rows - lo, cv2.INTER_LINEAR)
    votes = cv2.blur(votes, (max(19, int(median_h * 2.3) | 1), 1))
    votes *= np.exp(-.5 * (offsets / (.64 * extent)) ** 2)
    i = np.argmax(votes, axis=0).clip(1, len(offsets) - 2)
    cols = np.arange(len(x))
    a, b, c = votes[i - 1, cols], votes[i, cols], votes[i + 1, cols]
    correction = i - extent + np.clip(.5 * (c - a) / np.maximum(.001, 2 * b - a - c), -.5, .5)
    confidence = np.clip((b - 5) / 14, 0, 1)
    rail = _smooth1d(y + correction * confidence, 3.)
    middle = np.rint(kp["top"] - .5 * height).astype(int).clip(0, len(small) - 1)
    if (np.ptp(small[middle, x], axis=1) > 65).mean() > .55:
        # Full-colour graphics often have a stronger edge on top of the
        # letters than on the cap itself. Fit across the whole panel instead.
        span = kp["top"] - rail
        if np.std(span) < .19 * np.mean(span):
            rail = _smooth1d(kp["top"], 9.) - np.percentile(span, 70)
    return rail


def _smooth_bend(y: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth a curve while preserving the slope where it leaves the image."""
    r = min(len(y) // 2, max(5, int(2.5 * sigma)))
    x = np.arange(r)
    left = (y[2 * r - 1] - y[r // 2]) / (2 * r - 1 - r // 2)
    right = (y[-1 - r // 2] - y[-2 * r]) / (2 * r - 1 - r // 2)
    a = _centre(y[:r] - x * left)
    b = _centre(y[-r:] - (x - r + 1) * right)
    padded = np.r_[a + (x - r) * left, y, b + (x + 1) * right]
    return _smooth1d(padded, sigma)[r:-r]


def _bend_edges(small: np.ndarray, kp: dict, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the two boundaries in local coordinates around the bend.

    A dark ad can have the same luminance as the glass. A rise in chroma
    still reveals the cap. Where the cap disappears behind a player or post,
    interpolate the local board height instead of extrapolating a straight rail.
    """
    z = np.arange(len(height))
    xs = (z + kp["x0"]).astype(np.float32)

    def strip(y, radius):
        yy = (y[None, :] + np.arange(-radius, radius + 1)[:, None]).astype(np.float32)
        return cv2.remap(small, np.broadcast_to(xs, yy.shape), yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # The HSV mask on a steep diagonal is quantised and spread by chroma
    # subsampling. Locate the centre of the yellow transition under it.
    kick = kp["top"] - .5
    prior = _smooth_bend(kick, 5.)
    blue, green, red = cv2.split(strip(prior, 4).astype(np.float32))
    yellow = np.maximum(np.minimum(green, red) - blue, 0)
    rising = np.diff(yellow, axis=0).clip(0, 100)
    rising *= np.array([.15, .35, .75, 1, 1, .75, .35, .15])[:, None]
    support = rising.sum(0)
    shift = (rising * (np.arange(8) - 3.5)[:, None]).sum(0) / np.maximum(1, support)
    valid = (support > 28) & (yellow[4:].max(0) > 45)
    if valid.sum() > 12:
        kick = _smooth_bend(prior + np.interp(z, z[valid], shift[valid]), 3.2)

    scale = _centre(height)
    origin = kick - height
    radius = int(np.clip(scale * .36, 5, 15))
    cap = strip(origin, radius)
    gray = cv2.cvtColor(cap, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b, g, r = cv2.split(cap)
    chroma = (cv2.max(b, cv2.max(g, r)) - cv2.min(b, cv2.min(g, r))).astype(np.float32)
    votes = np.maximum(np.diff(gray, axis=0), 1.12 * np.diff(chroma, axis=0)).clip(0, 52)
    votes *= np.clip((140 - gray[:-1]) / 48, .1, 1)
    votes = cv2.blur(votes, (int(np.clip(scale, 11, 24)) | 1, 1))
    offsets = (np.arange(2 * radius) - radius + .5)[:, None]
    votes *= np.exp(-.5 * (offsets / (.62 * radius)) ** 2)
    idx = np.argmax(votes, 0).clip(1, 2 * radius - 2)
    a, peak, c = votes[idx - 1, z], votes[idx, z], votes[idx + 1, z]
    corr = idx - radius + .5 + np.clip(.5 * (c - a) / np.maximum(.001, 2 * peak - a - c), -.5, .5)
    raw = origin + corr
    good = peak > 10
    if good.sum() <= 12:
        return kick, _snap_rail(small, kp, height)
    meas = np.interp(z, z[good], (kick - raw)[good])
    profile = _smooth_bend(np.clip(meas, height - .36 * scale, height + .36 * scale), 6.)
    confidence = np.clip((peak - 4) / 12., 0, 1)
    ref = kick - profile
    rail = _smooth_bend(ref + np.clip(raw - ref, -1.5, 1.5) * confidence, 3.5)
    return kick, rail - .21


def _painted_bend(small, sx, kick, rail):
    """Follow the red cap if a warm printed panel confuses the yellow line."""
    height = _centre(kick - rail)
    if height < 20 or len(sx) < .55 * small.shape[1]:
        return kick, rail
    # Require a broad warm graphic and a thin, distinct maroon rail.
    x = sx.astype(int)
    mid = np.rint(.5 * (kick + rail)).astype(int).clip(0, len(small) - 1)
    samples = small[mid, x].astype(np.int16)
    if np.mean((samples[:, 2] - samples[:, 0] > 48) & (samples[:, 1] - samples[:, 0] > 12)) < .12:
        return kick, rail
    radius = min(28, int(.61 * height))
    offsets = np.arange(-radius, radius + 1)[:, None]
    y = np.rint(rail).astype(int) + offsets
    b, g, r = cv2.split(small[y.clip(0, len(small) - 1), x].astype(np.int16))
    maroon = ((r - g > 45) & (r - b > 31) & (g - b < 14) & (g < 102)).view(np.uint8)
    # A broad red panel can win the rail vote by itself. Reject that fit
    # when the apparent cap is too thick across much of the rink.
    if np.mean(maroon.sum(axis=0) > 6) > .24:
        return kick, rail
    hits = cv2.boxFilter(maroon, cv2.CV_16U, (5, 3), normalize=False)
    score = 1.0 * hits - .25 * abs(offsets + 2)
    best = np.argmax(score, axis=0)
    col = np.arange(len(x))
    good = hits[best, col] >= 8
    if good.mean() < .49 or min(a.mean() for a in np.array_split(good, 3)) < .30:
        return kick, rail
    centre = y[best, col]
    low = np.maximum(0, best - 1)
    high = np.minimum(best + 3, len(y) - 1)
    band = maroon & (y >= y[low, col]) & (y <= y[high, col])
    end = (y * band).max(0)
    good &= end > 0
    if good.mean() < .42:
        return kick, rail
    fit = np.interp(x, x[good], end[good] + .45)
    fit = _smooth1d(_median1d(fit, 11), 3.)
    near = (np.abs(centre - fit) < 6) & good
    if not near.any():
        return kick, rail
    # Fit slowly varying panel height across any spurious jump. A
    # blocked rail has to rejoin the physical kickplate on both sides.
    thickness = kick - fit
    local = _smooth1d(_median1d(thickness, 89), 11.)
    clean = near & (abs(thickness - local) < .095 * height) & (thickness > .57 * height)
    if clean.mean() < .38:
        return kick, rail
    baseline = _smooth1d(np.interp(x, x[clean], thickness[clean]), 8.)
    reliable = cv2.blur(near[None].astype(np.float32), (65, 1))[0] > .30
    repair = (abs(thickness - baseline) > .075 * height) & reliable
    corrected = np.where(repair, fit + baseline, kick)
    top = np.where(reliable, fit, rail)
    # A photographic ad may contain the same yellows as the kickplate.
    # Detect its deeper, strongly saturated run separately, then fit the
    # distance between the two rails through partially occluded columns.
    offsets = np.arange(int(.47 * height), int(1.60 * height) + 1)[:, None]
    y = np.rint(fit).astype(int) + offsets
    b, g, r = cv2.split(small[y.clip(0, len(small) - 1), x].astype(np.int16))
    gold = ((r > 148) & (g > 107) & (r - b > 119) & (g - b > 79) & (r - g < 78))
    runs = cv2.morphologyEx(gold.view(np.uint8), cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    # Only short, continuous gold runs with a plausible width are anchors.
    count = runs.sum(0)
    rows = y[0] + runs.argmax(0) - 1.
    clean = near & (count >= 3) & (count < .33 * height)
    if clean.mean() > .40:
        measured = rows - fit
        median = _smooth1d(_median1d(np.interp(x, x[clean], measured[clean]), 19), 5.)
        anchor = clean & (np.abs(measured - median) < 2.8)
        if anchor.mean() > .38:
            supported = cv2.blur(anchor[None].astype(np.float32), (101, 1))[0] > .24
            model = _smooth1d(_median1d(np.interp(x, x[anchor], measured[anchor]), 9), 4.)
            fixed = reliable & supported & (abs(model - height) < .44 * height)
            corrected = np.where(fixed, fit + model, corrected)
    return corrected, top


def _end_view(small, sx, kick, rail):
    """Recover the cap on both receding walls of a behind-goal view."""
    w = len(kick)
    if w < .84 * small.shape[1]:
        return rail
    middle = slice(w * 2 // 5, w * 3 // 5)
    base = _centre(kick[middle])
    depth = kick - base
    if (min(depth[:20].mean(), depth[-20:].mean()) < w * .055
            or np.ptp(kick[middle]) > w * .025
            or _centre((kick - rail)[middle]) > w * .024):
        return rail
    # Locate the broad transition from dark glass to light boards above
    # each plate. Its height in this view increases towards both ends.
    idx = sx.astype(int)
    estimate = kick - .235 * depth - w * .011
    offsets = np.arange(-12, 13)[:, None]
    y = np.rint(estimate).astype(int) + offsets
    if y.min() < 1 or y.max() + 2 >= len(small):
        return rail
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    band = gray[y, idx].astype(np.float32)
    diff = band[2:] - band[:-2]
    prior = -np.abs(offsets[1:-1]) * 3
    score = diff + prior - np.maximum(155. - band[2:], 0.)
    valid = y[1:-1] < kick - 3
    best = np.argmax(np.where(valid, score, -1000), 0)
    xi = np.arange(w)
    match = y[1:-1][best, xi]
    good = (diff[best, xi] > 53) & (band[2:][best, xi] > 146) & (band[:-2][best, xi] < 132)
    if min(a.mean() for a in np.array_split(good, 3)) < .26:
        return rail
    # Interpolate offset, not the absolute row. A player can cover
    # twenty columns at the bend without making the rail horizontal.
    delta = match - estimate
    bias = np.interp(xi, xi[good], delta[good])
    return estimate + _smooth1d(_median1d(bias, 19), 5.) + .25


def _corner_tip(small: np.ndarray, x: int, direction: int, rail: np.ndarray, kick: np.ndarray) -> np.ndarray:
    """Follow a bright panel just past the last visible yellow, up to half a board height.

    In a tight turn the kick plate disappears behind the near glass before
    the cap does. Require a continuous, independently visible rail and board
    surface. Leave the end untouched if the crowd or foreground intervenes.
    """
    height = kick[-1] - rail[-1]
    space = small.shape[1] - x if direction > 0 else x + 1
    n = min(space, int(.52 * height), 16)
    if n < 1 or height < 12 or len(rail) < 24:
        return np.empty(0)
    slope = (rail[-1] - rail[-13]) / 12
    if not .22 < slope < 1.3 or kick[-1] - kick[-13] < 2:
        return np.empty(0)
    xx = x + direction * np.arange(n)
    base = np.rint(rail[-1] + slope * np.arange(1, n + 1)).astype(int)
    yy = base + np.arange(-3, int(height) - 1)[:, None]
    if yy.max() >= len(small) or yy.min() < 0:
        return np.empty(0)
    gray = cv2.cvtColor(small[yy, xx], cv2.COLOR_BGR2GRAY)
    grad = np.diff(gray[:10].astype(np.float32), axis=0)
    peak = grad.max(0)
    offset = grad.argmax(0) - 2.5
    valid = (peak > 19) & (gray[6:].mean(0) > 100) & (offset > -2)
    # A narrow glass post may interrupt a strong edge for one sample.
    stop = np.flatnonzero(~valid[:-1] & ~valid[1:])
    if len(stop):
        valid[stop[0]:] = False
    good = np.flatnonzero(valid)
    if not len(good) or good[0] > 1:
        return np.empty(0)
    visible = base[good] + offset[good]
    path = np.interp(np.arange(good[-1] + 1), np.r_[-1, good], np.r_[rail[-1], visible])
    if np.any(np.abs(np.diff(np.r_[rail[-1], path]) - slope) > 1.9):
        return np.empty(0)
    return _smooth1d(np.r_[rail[-1], path, path[-1] + slope], .85)[1:-1]


def _behind_player(yellow: np.ndarray, x: int, direction: int, rail: np.ndarray, kick: np.ndarray,
                   thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """Continue straight boards to the picture edge behind a player who stands there.

    Only when the kick plate comes into view again next to the edge, at the
    height where the visible part points. Returns the rail and the kick plate.
    """
    none = np.empty(0), np.empty(0)
    height, width = yellow.shape
    n = width - x if direction > 0 else x + 1
    if not 3 <= n <= .08 * width or len(kick) < .5 * width:
        return none
    # The player also bends the measured lines. Look further back.
    at = np.arange(1. - len(kick) // 3, 1)
    line, good = kick[-len(at):], np.ones(len(at), bool)
    for _ in range(3):
        slope, start = np.polyfit(at[good], line[good], 1)
        off = np.abs(slope * at + start - line)
        good = off <= max(.6, np.median(off))
    if abs(slope) > .06 or (off < 1.).mean() < .7:
        return none
    bottom = start + slope * np.arange(1., n + 1)
    top = bottom - np.median((kick - rail)[-len(at):])
    columns = x + direction * np.arange(n)
    middle, above = np.rint(bottom + .5 * thickness + .5).astype(int), np.rint(bottom).astype(int) - 3
    if middle.max() >= height or above.min() < 0:
        return none
    plate = (yellow[middle, columns] > 0) & (yellow[above, columns] == 0)
    if not plate[-3:].all() or plate.sum() < 4:
        return none
    return top, bottom


def downscale(frame: np.ndarray, det_width: int = 640) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.resize(frame, (det_width, max(1, round(h * det_width / w))), interpolation=cv2.INTER_AREA)


# Real boards are three to five times as tall as their kick plate.
THICKEST_PLATE = .6


def plausible(g: BoardGeometry) -> bool:
    """Whether the proportions can be those of rink boards, and not of a jersey or a part of the plate."""
    return float(np.median(g.kick_bottom - g.kick_top)) < THICKEST_PLATE * float(np.median(g.kick_top - g.board_top))


def detect_board(frame: np.ndarray, det_width: int = 640, small: np.ndarray | None = None,
                 *, min_ratio: float = .8, search: np.ndarray | None = None) -> BoardGeometry | None:
    """Detect the far-board band in a full-res BGR frame. None when no plausible board is visible."""
    h, w = frame.shape[:2]
    s = det_width / w
    if small is None:
        small = downscale(frame, det_width)
    kp = detect_kickplate(small, search=search)
    if kp is None:
        return None
    hb = estimate_board_height(small, kp, r_min=min_ratio)
    inv = 1.0 / s
    sx = np.arange(kp["x0"], kp["x1"], dtype=np.float64)
    kick = kp["top"] - .5
    bent = len(kick) >= 64 and np.ptp(kick) > .02 * det_width and np.max(np.abs(kick[28:] - kick[:-28])) >= 3.8
    if bent:
        # A saturated painted cap (often red) already creates a strong
        # chroma edge on its *glass* side. In that case use just the
        # luminance step into the white board as on straight sections.
        y = np.rint(kick - hb).astype(int) + np.arange(-4, 2)[:, None]
        samples = small[y.clip(0, len(small) - 1), np.arange(kp["x0"], kp["x1"])]
        painted_cap = (np.ptp(samples, axis=2).max(0) > 50).mean() > .55
    if bent and not painted_cap:
        kick, rail = _bend_edges(small, kp, hb)
    else:
        rail = _snap_rail(small, kp, hb)
    upper = kp["upper"] + .5
    supported = np.abs(upper - rail) < .2 * hb
    if supported.mean() > .32:
        # Use the underside of the yellow cap, never the glass above it.
        cap_height = np.interp(sx, sx[supported], (kick - upper)[supported])
        rail = kick - _smooth1d(_median1d(cap_height, 11), 4.)
    if "merged" in kp:
        # A level lower edge does not guarantee a reliable cap on top of a
        # solid yellow panel. Bound a rise into the crowd only if exposed
        # sections independently agree on a level cap.
        near = cv2.dilate(kp["merged"][None].astype(np.uint8), np.ones((1, 25), np.uint8))[0] > 0
        exposed = rail[~near]
        if len(exposed) > .40 * len(rail):
            anchor = _centre(exposed)
            if (np.abs(exposed - anchor) <= 2.).mean() > .80:
                rail[near] = np.maximum(rail[near], anchor - 1.)
    if bent:
        kick, rail = _painted_bend(small, sx, kick, rail)
        rail = _end_view(small, sx, kick, rail)
        rail = follow_cap(small, sx, kick, rail)
    rail = gold_cap(small, sx, kick, rail)
    if np.min(kick - rail) < 1.0:
        return None
    left = _corner_tip(small, kp["x0"] - 1, -1, rail[::-1], kick[::-1])[::-1]
    right = _corner_tip(small, kp["x1"], 1, rail, kick)
    thickness = kick_thickness(kp)
    evidence = kp["evidence"]
    if not bent:
        ends = [_behind_player(kp["mask"], x, way, rail[::way], kick[::way], float(np.median(thickness)))
                for x, way in ((kp["x0"] - 1, -1), (kp["x1"], 1))]
        more = [len(top) for top, _ in ends]
        if any(more):
            kick = np.r_[ends[0][1][::-1], kick, ends[1][1]]
            rail = np.r_[ends[0][0][::-1], rail, ends[1][0]]
            thickness = np.pad(np.broadcast_to(thickness, len(kick) - sum(more)), more, mode="edge")
            evidence = np.pad(evidence, more)
            sx = np.arange(kp["x0"] - more[0], kp["x1"] + more[1], dtype=np.float64)
            left = right = np.empty(0)
    if len(left) or len(right):
        # Keep the lower boundary slightly inside the panel where it is
        # inferred. Do not use inferred samples as new kick plate evidence.
        kick = np.r_[left + kick[0] - rail[0] - 1, kick, right + kick[-1] - rail[-1] - 1]
        rail = np.r_[left, rail, right]
        thickness = np.pad(thickness, (len(left), len(right)), mode="edge")
        evidence = np.pad(evidence, (len(left), len(right)))
        sx = np.arange(kp["x0"] - len(left), kp["x1"] + len(right), dtype=np.float64)
    fx0 = int(np.ceil(sx[0] * inv))
    fx1 = int(min(w, np.ceil((sx[-1] + 1) * inv)))
    if fx1 - fx0 < 2:
        return None
    fgrid = (np.arange(fx0, fx1, dtype=np.float64) + .5) * s - .5
    # small pixel centres: y_full = (y_small + 0.5) / s - 0.5
    def up(arr: np.ndarray) -> np.ndarray:
        return (np.interp(fgrid, sx, arr) + 0.5) * inv - 0.5
    kick_top = up(kick)
    kick_bot = up(kick + thickness)
    board_top = up(rail) + .72
    evidence = np.interp(fgrid, sx, evidence.astype(np.float64)) > 0.5
    conf = _confidence(small, kp, hb)
    return BoardGeometry(fx0, fx1, kick_top, kick_bot, board_top, evidence, conf)


def _confidence(small: np.ndarray, kp: dict, hb: np.ndarray) -> float:
    """Heuristic 0..1: long, well-evidenced, smooth kick plate with bright ice below it."""
    h, w = small.shape[:2]
    span = (kp["x1"] - kp["x0"]) / w
    ev = kp["evidence"].mean()
    # ice check: just below the kick plate should be bright and unsaturated for most columns
    xs = np.arange(kp["x0"], kp["x1"])
    yi = np.clip((kp["bottom"] + 4).astype(int), 0, h - 1)
    ice = cv2.cvtColor(small[yi, xs][None], cv2.COLOR_BGR2HSV)[0]
    ice_frac = float(np.mean((ice[:, 1] < 60) & (ice[:, 2] > 150)))
    plaus = float(np.mean((hb > 1.0) & (hb < 0.25 * h)))
    c = min(1.0, span / 0.35) * min(1.0, ev / 0.6) * min(1.0, ice_frac / 0.5) * plaus
    return float(np.clip(c, 0.0, 1.0))
