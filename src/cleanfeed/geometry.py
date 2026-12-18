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

import cv2
import numpy as np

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


def _smooth1d(y: np.ndarray, sigma: float) -> np.ndarray:
    if len(y) < 3 or sigma <= 0:
        return y
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(y, r, mode="edge")
    return np.convolve(pad, k, mode="valid")


def _median1d(y: np.ndarray, k: int) -> np.ndarray:
    if len(y) < k:
        return y
    r = k // 2
    pad = np.pad(y, r, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    return np.median(win, axis=1)


def detect_kickplate(small: np.ndarray, min_width_frac: float = 0.06) -> dict | None:
    """Find the kick-plate curve in a downscaled frame.

    Returns per-column arrays (in small-frame coords) for the chain of thin, long yellow components
    that best forms one continuous curve, or None when no plausible kick plate exists.
    """
    h, w = small.shape[:2]
    ym = yellow_mask(small)
    ym = cv2.morphologyEx(ym, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ym, connectivity=8)
    cands = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if cw < min_width_frac * w:
            continue
        thickness = area / cw
        if thickness > 0.06 * h or thickness < 1.0:
            continue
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
        bx, by, bw, bh = stats[i][:4]
        comp = labels[by:by + bh, bx:bx + bw] == i        # bounding-box crop only
        lc = np.where(comp.any(axis=0))[0]
        cols = lc + bx
        rows_top = np.argmax(comp[:, lc], axis=0) + by
        rows_bot = by + bh - 1 - np.argmax(comp[::-1, lc], axis=0)
        if idx > 0:
            if taken[cols].mean() > 0.2:
                continue
            # continuity: compare with chain value at nearest taken column
            tc = np.where(taken)[0]
            nearest_gap = []
            for c, r in ((cols[0], rows_top[0]), (cols[-1], rows_top[-1])):
                j = tc[np.argmin(np.abs(tc - c))]
                nearest_gap.append((abs(j - c), abs(top[j] - r)))
            gap_x, gap_y = min(nearest_gap)
            if gap_y > 0.08 * h + 0.25 * gap_x:
                continue
        free = ~taken[cols]
        top[cols[free]] = rows_top[free]
        bot[cols[free]] = rows_bot[free]
        taken[cols] = True

    valid = ~np.isnan(top)
    xs = np.where(valid)[0]
    if len(xs) < min_width_frac * w:
        return None
    x0, x1 = xs[0], xs[-1] + 1
    evidence = valid[x0:x1].copy()
    grid = np.arange(x0, x1)
    t = np.interp(grid, xs, top[xs])
    b = np.interp(grid, xs, bot[xs])
    # robustify: occluders sitting on the kick plate shift its visible top downward; median then smooth
    t = _smooth1d(_median1d(t, 7), 1.5)
    b = _smooth1d(_median1d(b, 7), 1.5)
    return {"x0": int(x0), "x1": int(x1), "top": t, "bottom": np.maximum(b, t + 1), "evidence": evidence,
            "mask": ym}


def robust_polyfit(x: np.ndarray, y: np.ndarray, deg: int, iters: int = 4, w0: np.ndarray | None = None
                   ) -> np.ndarray:
    """Huber-IRLS polynomial fit; returns fitted values at x."""
    xn = (x - x.mean()) / max(1e-6, x.std())
    w = np.ones_like(y) if w0 is None else w0.astype(np.float64).copy()
    fit = np.full_like(y, np.median(y))
    for _ in range(iters):
        if w.sum() < deg + 2:
            break
        c = np.polyfit(xn, y, deg, w=np.sqrt(w))
        fit = np.polyval(c, xn)
        r = y - fit
        s = 1.4826 * np.median(np.abs(r[w > 0])) + 1e-6
        k = 1.5 * s
        hub = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
        w = hub if w0 is None else hub * (w0 > 0)
    return fit


def kick_thickness(kp: dict) -> np.ndarray:
    """Smooth per-column kick-plate thickness (small px) from evidence columns (cached in kp)."""
    if "thick" in kp:
        return kp["thick"]
    kp["thick"] = _kick_thickness(kp)
    return kp["thick"]


def _kick_thickness(kp: dict) -> np.ndarray:
    meas = kp["bottom"] - kp["top"] + 1
    xs = np.arange(len(meas), dtype=np.float64)
    ev = kp["evidence"]
    if ev.sum() < 8:
        return np.full_like(meas, max(1.5, float(np.median(meas))))
    deg = 3 if len(meas) > 60 else 1
    return np.maximum(robust_polyfit(xs, meas.astype(np.float64), deg, w0=ev.astype(np.float64)), 1.5)


def estimate_board_height(small: np.ndarray, kp: dict, r_min: float = 0.8, r_max: float = 6.0) -> np.ndarray:
    """Per-column board-face height above the kick plate (small-frame px).

    Board face and kick plate are adjacent on the same vertical surface, so (board height / kick
    plate height) is locally perspective-invariant. Sample the vertical luminance gradient in that
    ratio coordinate across all columns: the board top is the one dark(glass)->bright(board) step
    that lines up at the same ratio everywhere, while ad lettering edges scatter. Pick the peak of
    the column-median profile, then refine per column near it and fit a smooth curve.
    """
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    dy = np.zeros_like(gray)
    dy[1:-1] = gray[2:] - gray[:-2]          # positive where it gets brighter going down
    h = small.shape[0]
    x0, x1 = kp["x0"], kp["x1"]
    top = kp["top"]
    thick = kick_thickness(kp)
    xs = np.arange(x0, x1)
    rs = np.linspace(r_min, r_max, 105)
    ys = top[None, :] - rs[:, None] * thick[None, :]            # (R, X)
    yi = np.clip(ys, 0, h - 1.001)
    y0 = np.floor(yi).astype(int)
    fr = yi - y0
    samp = dy[y0, xs[None, :]] * (1 - fr) + dy[y0 + 1, xs[None, :]] * fr
    samp[ys < 0] = np.nan
    ev = kp["evidence"]
    cols = samp[:, ev] if ev.sum() >= 8 else samp
    cols = cols[:, ::3]                       # the consensus needs a sample of columns, not all
    valid = ~np.isnan(cols)
    prof = np.median(np.where(valid, cols, 0.0), axis=1)   # off-frame samples vote "no edge"
    prof[valid.mean(axis=1) < 0.5] = -1e9
    prof_s = _smooth1d(prof, 1.0)
    k = int(np.argmax(prof_s))
    r_star = float(rs[k])
    self_conf = float(prof_s[k])
    # per-column refinement within +-20% of r_star
    band = np.abs(rs - r_star) <= 0.2 * r_star
    sub = np.where(band[:, None], np.nan_to_num(samp, nan=-1e9), -1e9)
    kk = np.argmax(sub, axis=0)
    strength = sub[kk, np.arange(len(xs))]
    r_col = rs[kk]
    good = strength > max(6.0, 0.5 * self_conf)
    if good.sum() >= 8:
        r_fit = robust_polyfit(np.arange(len(xs), dtype=np.float64), r_col, 2, w0=good.astype(np.float64))
        r_fit = np.clip(r_fit, 0.85 * r_star, 1.15 * r_star)
    else:
        r_fit = np.full(len(xs), r_star)
    kp["board_ratio"] = r_star
    kp["board_edge_strength"] = self_conf
    return r_fit * thick


def downscale(frame: np.ndarray, det_width: int = 640) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.resize(frame, (det_width, max(1, round(h * det_width / w))), interpolation=cv2.INTER_AREA)


def detect_board(frame: np.ndarray, det_width: int = 640, small: np.ndarray | None = None) -> BoardGeometry | None:
    """Detect the far-board band in a full-res BGR frame. None when no plausible board is visible."""
    h, w = frame.shape[:2]
    s = det_width / w
    if small is None:
        small = downscale(frame, det_width)
    kp = detect_kickplate(small)
    if kp is None:
        return None
    hb = estimate_board_height(small, kp)
    inv = 1.0 / s
    # full-res column grid
    fx0 = int(np.ceil(kp["x0"] * inv))
    fx1 = int(min(w, np.floor((kp["x1"] - 1) * inv) + 1))
    if fx1 - fx0 < 2:
        return None
    sx = np.arange(kp["x0"], kp["x1"], dtype=np.float64)
    fgrid = np.arange(fx0, fx1, dtype=np.float64) * s  # full-res column -> small coords
    # small pixel centres: y_full = (y_small + 0.5) / s - 0.5
    def up(arr: np.ndarray) -> np.ndarray:
        return (np.interp(fgrid, sx, arr) + 0.5) * inv - 0.5
    kick_top = up(kp["top"])
    kick_bot = up(kp["top"] + kick_thickness(kp))
    board_top = up(kp["top"] - hb)
    evidence = np.interp(fgrid, sx, kp["evidence"].astype(np.float64)) > 0.5
    conf = _confidence(small, kp, hb)
    return BoardGeometry(fx0, fx1, kick_top, kick_bot, board_top, evidence, conf)


def _confidence(small: np.ndarray, kp: dict, hb: np.ndarray) -> float:
    """Heuristic 0..1: long, well-evidenced, smooth kick plate with bright ice below it."""
    h, w = small.shape[:2]
    span = (kp["x1"] - kp["x0"]) / w
    ev = kp["evidence"].mean()
    # ice check: just below the kick plate should be bright and unsaturated for most columns
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    xs = np.arange(kp["x0"], kp["x1"])
    yi = np.clip((kp["bottom"] + 4).astype(int), 0, h - 1)
    ice = hsv[yi, xs]
    ice_frac = float(np.mean((ice[:, 1] < 60) & (ice[:, 2] > 150)))
    plaus = float(np.mean((hb > 1.0) & (hb < 0.25 * h)))
    c = min(1.0, span / 0.35) * min(1.0, ev / 0.6) * min(1.0, ice_frac / 0.5) * plaus
    return float(np.clip(c, 0.0, 1.0))
