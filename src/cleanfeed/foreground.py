"""Foreground (keep) mask inside the board band.

Classical baseline cue: occlusion of the kick plate. Anything standing in front of the boards
(players, officials, the net, sticks reaching the ice) crosses the kick plate line, so in those
columns the kick plate is not yellow. The kick plate is sampled at FULL resolution so that thin
sticks (2-3 px) are not lost to downscaling. Occluded column runs are widened by a safety margin
and the whole band height is kept there. This is deliberately conservative: it never deletes a
player at the boards, at the cost of leaving some ad pixels visible next to them.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import YELLOW_HI, YELLOW_LO, BoardGeometry


def kickplate_occlusion(frame, g: BoardGeometry, samples: int = 3) -> np.ndarray:
    """Bool per board column: True where the kick plate is hidden by something in front of it.

    ``frame`` is a BGR numpy array or a frame accessor (``cleanfeed.frames``) with sample_points.
    """
    if isinstance(frame, np.ndarray):
        from .frames import CpuFrame
        frame = CpuFrame(frame)
    h = frame.height
    xs = np.arange(g.x0, g.x1)
    fr = np.linspace(0.3, 0.7, samples)[:, None]
    ys = np.clip(np.round(g.kick_top[None, :] + fr * (g.kick_bottom - g.kick_top)[None, :]).astype(int), 0, h - 1)
    px = frame.sample_points(ys, np.broadcast_to(xs[None, :], ys.shape))      # (samples, N, 3) BGR
    hsv = cv2.cvtColor(np.ascontiguousarray(px, dtype=np.uint8), cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    if samples == 3:
        # The default majority vote needs no integer reduction or RGB-sized
        # temporaries. Keep the original tie rule for other sample counts.
        a, b, c = yellow
        return ((a & b) | ((a | b) & c)) == 0
    return (yellow == 0).sum(axis=0) >= (samples + 1) // 2


def caprail_occlusion(frame, g: BoardGeometry, offsets: tuple[float, ...] = (0.04, 0.10),
                      thresh: float = 40.0, win_frac: float = 3.0, cont_thresh: float = 35.0,
                      below_frac: float = 0.06) -> np.ndarray:
    """Bool per board column: True where something crosses the TOP edge of the board.

    Ad content never extends above the board face, but raised sticks, gloves and heads do. The
    rows just above the board top (cap rail) are compared with their running median along the
    board; columns that deviate strongly in every sampled row AND look continuous across the
    edge (the pixel just inside the board matches the one just above it: the same object crosses
    the edge) are treated like kick-plate occlusions. It is a spatial test, so it works on the
    very first frame of a shot.
    """
    if isinstance(frame, np.ndarray):
        from .frames import CpuFrame
        frame = CpuFrame(frame)
    xs = np.arange(g.x0, g.x1)
    band_h = np.maximum(g.kick_top - g.board_top, 1.0)
    fr = np.asarray(offsets, np.float32)[:, None]
    ys = np.clip(np.round(g.board_top[None, :] - fr * band_h[None, :]).astype(int), 0, frame.height - 1)
    px = np.asarray(frame.sample_points(ys, np.broadcast_to(xs[None, :], ys.shape)), np.float32)   # (k, N, 3)
    win = int(max(5, win_frac * float(np.median(band_h)))) | 1
    if px.shape[1] < win:
        return np.zeros(len(xs), bool)
    med = np.stack([np.stack([cv2.medianBlur(np.ascontiguousarray(px[k, :, c]).astype(np.uint8)[None, :], 5)[0]
                              for c in range(3)], -1) for k in range(px.shape[0])]).astype(np.float32)
    # median over a long window: a box over the 5-tap median (cheap, robust to single objects)
    kernel = np.ones(win, np.float32) / win
    base = np.stack([np.stack([np.convolve(med[k, :, c], kernel, mode="same") for c in range(3)], -1)
                     for k in range(px.shape[0])])
    dev = np.abs(px - base).max(axis=2)                                   # (k, N)
    yb = np.clip(np.round(g.board_top + below_frac * band_h).astype(int), 0, frame.height - 1)
    below = np.asarray(frame.sample_points(yb[None, :], xs[None, :]), np.float32)[0]
    continuous = np.abs(px[0] - below).max(axis=1) < cont_thresh
    return (dev > thresh).all(axis=0) & continuous


def fill_gaps(occ: np.ndarray, max_gap: np.ndarray | float) -> np.ndarray:
    """Mark short unoccluded gaps between two occluded runs as occluded (goal nets: the kick plate
    shows through the mesh between the posts; two players with sticks between them)."""
    idx = np.where(occ)[0]
    if len(idx) < 2:
        return occ
    out = occ.copy()
    gaps = np.diff(idx)
    lim = np.broadcast_to(np.asarray(max_gap, np.float32), occ.shape)
    for i in np.where((gaps > 1) & (gaps <= lim[idx[:-1]]))[0]:
        out[idx[i]:idx[i + 1]] = True
    return out


def keep_columns(frame, g: BoardGeometry, margin_frac: float = 0.35, min_margin: int = 4,
                 min_run: int = 2, occ: np.ndarray | None = None,
                 gap_frac: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Bool per frame column: keep the whole board band there. Also returns the occlusion vector.

    Pass a previously computed raw ``occ`` (kickplate_occlusion) to avoid sampling twice.
    """
    w = frame.shape[1] if isinstance(frame, np.ndarray) else frame.width
    if occ is None:
        occ = kickplate_occlusion(frame, g)
    # ignore isolated 1-px dropouts (compression noise); a real stick is >= 2 px at 1080p
    if min_run > 1 and occ.any():
        k = np.ones(min_run, np.int32)
        runs = np.convolve(occ.astype(np.int32), k, mode="same") >= min_run
        occ = occ & (runs | np.roll(runs, 1) | np.roll(runs, -1))
    band_h = np.maximum(g.kick_top - g.board_top, 1.0)
    if gap_frac > 0 and occ.any():
        occ = fill_gaps(occ, gap_frac * band_h)
    margin = np.maximum(min_margin, margin_frac * band_h).astype(int)
    keep_cols = np.zeros(w, bool)
    idx = np.where(occ)[0]
    if len(idx):
        # widen each occluded column by its local margin (vectorised via cumulative coverage)
        starts = np.clip(idx + g.x0 - margin[idx], 0, w)
        ends = np.clip(idx + g.x0 + margin[idx] + 1, 0, w)
        cover = np.zeros(w + 1, np.int32)
        np.add.at(cover, starts, 1)
        np.add.at(cover, ends, -1)
        keep_cols = np.cumsum(cover)[:w] > 0
    return keep_cols, occ


def keep_mask(frame: np.ndarray, g: BoardGeometry, **kw) -> tuple[np.ndarray, np.ndarray]:
    """uint8 0/255 full-frame keep mask (whole columns) and the occlusion vector."""
    keep_cols, occ = keep_columns(frame, g, **kw)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[:, keep_cols] = 255
    return mask, occ
