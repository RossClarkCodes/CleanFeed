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


def kickplate_occlusion(frame: np.ndarray, g: BoardGeometry, samples: int = 3) -> np.ndarray:
    """Bool per board column: True where the kick plate is hidden by something in front of it."""
    h = frame.shape[0]
    xs = np.arange(g.x0, g.x1)
    votes = np.zeros(len(xs), np.int32)
    for f in np.linspace(0.3, 0.7, samples):
        y = np.clip(np.round(g.kick_top + f * (g.kick_bottom - g.kick_top)).astype(int), 0, h - 1)
        px = frame[y, xs]                                     # (N, 3) BGR
        hsv = cv2.cvtColor(px[None, :, :], cv2.COLOR_BGR2HSV)[0]
        lo, hi = np.array(YELLOW_LO), np.array(YELLOW_HI)
        yellow = np.all((hsv >= lo) & (hsv <= hi), axis=1)
        votes += ~yellow
    return votes >= (samples + 1) // 2


def keep_columns(frame: np.ndarray, g: BoardGeometry, margin_frac: float = 0.35, min_margin: int = 4,
                 min_run: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Bool per frame column: keep the whole board band there. Also returns the occlusion vector."""
    w = frame.shape[1]
    occ = kickplate_occlusion(frame, g)
    # ignore isolated 1-px dropouts (compression noise); a real stick is >= 2 px at 1080p
    if min_run > 1 and occ.any():
        k = np.ones(min_run, np.int32)
        runs = np.convolve(occ.astype(np.int32), k, mode="same") >= min_run
        occ = occ & (runs | np.roll(runs, 1) | np.roll(runs, -1))
    band_h = np.maximum(g.kick_top - g.board_top, 1.0)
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
