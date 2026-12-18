"""Pipelines. ``build_default`` is what the app, CLI, benchmarks and acceptance tests use."""

from __future__ import annotations

import time

import numpy as np

from . import gpu
from .api import FrameResult
from .foreground import keep_columns
from .geometry import BoardGeometry, detect_board, downscale
from .reconstruct import BoardModel, render
from .shots import ShotTracker


class ClassicalPipeline:
    """Baseline A: kick-plate geometry + kick-plate occlusion keep-mask + smooth white board field.

    Safety rules: bypass (bit-exact passthrough) when geometry confidence is low; never blend
    geometry across a detected cut; keep whole board columns wherever the kick plate is occluded.
    """

    name = "classical"

    def __init__(self, det_width: int = 640, conf_on: float = 0.55, conf_hold: float = 0.4,
                 geom_smooth: float = 0.5, device: str = "auto", debug_masks: bool = True):
        self.device = ("cuda" if gpu.available() else "cpu") if device == "auto" else device
        self.compositor = gpu.GpuCompositor() if self.device == "cuda" else None
        self.debug_masks = debug_masks
        self.name = f"classical-{self.device}"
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
        small = downscale(frame, self.det_width)
        cut, (dx, dy), _ = self.shots.update(small, (frame.shape[1], frame.shape[0]))
        t["shot"] = (time.perf_counter() - t0) * 1e3
        if cut:
            self.model.reset()
            self.prev_geom = None
            self.editing = False

        t1 = time.perf_counter()
        g = detect_board(frame, self.det_width, small=small)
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
        keep_cols, occ = keep_columns(frame, g)
        t["foreground"] = (time.perf_counter() - t2) * 1e3

        t3 = time.perf_counter()
        field = self.model.update(frame, g, keep_cols=keep_cols, shift_x=dx)
        t["board_model"] = (time.perf_counter() - t3) * 1e3
        t4 = time.perf_counter()
        if self.compositor is not None:
            fg_gpu = self.compositor.upload(frame)
            t["upload"] = (time.perf_counter() - t4) * 1e3
            t5 = time.perf_counter()
            out_gpu, _ = self.compositor.composite(fg_gpu, g.x0, g.board_top, g.kick_top, field, keep_cols)
            t["composite"] = (time.perf_counter() - t5) * 1e3
            t6 = time.perf_counter()
            out = self.compositor.download(out_gpu)
            t["download"] = (time.perf_counter() - t6) * 1e3
        else:
            keep = np.zeros(frame.shape[:2], np.uint8)
            keep[:, keep_cols] = 255
            out, _ = render(frame, g, field, keep)
            t["composite"] = (time.perf_counter() - t4) * 1e3

        self.prev_geom = g
        self.editing = True
        t["total"] = (time.perf_counter() - t0) * 1e3
        board = fg = None
        if self.debug_masks:
            board = g.band_mask(frame.shape[:2])
            fg = board.copy()
            fg[:, ~keep_cols] = 0
        return FrameResult(
            output=out, edited=True, confidence=conf, board_mask=board, foreground_mask=fg,
            shot_cut=cut, timings_ms=t,
            debug={"geometry": g, "occluded_cols": occ, "keep_cols": keep_cols, "shift": (dx, dy)},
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


def build_default(device: str = "auto", debug_masks: bool = True) -> ClassicalPipeline:
    return ClassicalPipeline(device=device, debug_masks=debug_masks)
