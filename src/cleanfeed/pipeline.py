"""Pipelines. ``build_default`` is what the app, CLI, benchmarks and acceptance tests use."""

from __future__ import annotations

import time

import numpy as np

from .api import FrameResult
from .foreground import keep_mask
from .geometry import BoardGeometry, detect_board
from .reconstruct import BoardModel, render
from .shots import ShotTracker


class ClassicalPipeline:
    """Baseline A: kick-plate geometry + kick-plate occlusion keep-mask + smooth white board field.

    Safety rules: bypass (bit-exact passthrough) when geometry confidence is low; never blend
    geometry across a detected cut; keep whole board columns wherever the kick plate is occluded.
    """

    name = "classical"

    def __init__(self, det_width: int = 640, conf_on: float = 0.55, conf_hold: float = 0.4,
                 geom_smooth: float = 0.5):
        self.det_width = det_width
        self.conf_on = conf_on
        self.conf_hold = conf_hold
        self.geom_smooth = geom_smooth
        self.shots = ShotTracker()
        self.model = BoardModel()
        self.prev_geom: BoardGeometry | None = None
        self.editing = False

    def reset(self) -> None:
        self.shots.reset()
        self.model.reset()
        self.prev_geom = None
        self.editing = False

    def process(self, frame: np.ndarray) -> FrameResult:
        t = {}
        t0 = time.perf_counter()
        cut, (dx, dy), _ = self.shots.update(frame)
        t["shot"] = (time.perf_counter() - t0) * 1e3
        if cut:
            self.model.reset()
            self.prev_geom = None
            self.editing = False

        t1 = time.perf_counter()
        g = detect_board(frame, self.det_width)
        t["geometry"] = (time.perf_counter() - t1) * 1e3
        conf = g.confidence if g is not None else 0.0
        threshold = self.conf_hold if self.editing else self.conf_on
        if g is None or conf < threshold:
            self.editing = False
            self.prev_geom = None
            self.model.reset()
            t["total"] = (time.perf_counter() - t0) * 1e3
            return FrameResult(output=frame, edited=False, confidence=conf, shot_cut=cut, timings_ms=t)

        if self.prev_geom is not None and self.geom_smooth > 0:
            g = self._temporal_blend(g, self.prev_geom, dx, dy, frame.shape[1])

        t2 = time.perf_counter()
        keep, occ = keep_mask(frame, g)
        t["foreground"] = (time.perf_counter() - t2) * 1e3

        t3 = time.perf_counter()
        field = self.model.update(frame, g, keep_cols=keep[0] > 0, shift_x=dx)
        out, alpha = render(frame, g, field, keep)
        t["reconstruct"] = (time.perf_counter() - t3) * 1e3

        self.prev_geom = g
        self.editing = True
        t["total"] = (time.perf_counter() - t0) * 1e3
        board = g.band_mask(frame.shape[:2])
        fg = (keep > 0) & (board > 0)
        return FrameResult(
            output=out, edited=True, confidence=conf, board_mask=board,
            foreground_mask=fg.astype(np.uint8) * 255, shot_cut=cut, timings_ms=t,
            debug={"geometry": g, "occluded_cols": occ, "edit_alpha": alpha, "shift": (dx, dy)},
        )

    def _temporal_blend(self, g: BoardGeometry, prev: BoardGeometry, dx: float, dy: float,
                        width: int) -> BoardGeometry:
        """Blend detected curves with motion-compensated previous curves where they overlap."""
        p = prev.shifted(dx, dy, width=width)
        lo, hi = max(g.x0, p.x0), min(g.x1, p.x1)
        if hi - lo < 0.5 * g.width:
            return g
        a = self.geom_smooth
        out = BoardGeometry(g.x0, g.x1, g.kick_top.copy(), g.kick_bottom.copy(), g.board_top.copy(),
                            g.evidence, g.confidence)
        gs, ps = slice(lo - g.x0, hi - g.x0), slice(lo - p.x0, hi - p.x0)
        for name in ("kick_top", "kick_bottom", "board_top"):
            cur = getattr(out, name)
            prv = getattr(p, name)
            # only smooth sub-pixel jitter; a real jump (>2 px) means trust the new detection
            diff = prv[ps] - cur[gs]
            cur[gs] = np.where(np.abs(diff) < 2.0, cur[gs] + a * diff, cur[gs])
        return out


def build_default() -> ClassicalPipeline:
    return ClassicalPipeline()
