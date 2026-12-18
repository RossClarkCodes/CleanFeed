"""Pipelines. ``build_default`` is what the app, CLI, benchmarks and acceptance tests use."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import gpu
from .api import FrameResult
from .foreground import caprail_occlusion, keep_columns, kickplate_occlusion
from .frames import CpuFrame, GpuFrame
from .geometry import BoardGeometry, detect_board
from .plate import PLATE_ROWS, AdPlate
from .reconstruct import STRIP_ROWS, BoardModel, render
from .shots import ShotTracker


class ClassicalPipeline:
    """Baseline A: kick-plate geometry + kick-plate occlusion keep-mask + smooth white board field.

    Safety rules: bypass (bit-exact passthrough) when geometry confidence is low; never blend
    geometry across a detected cut; keep whole board columns wherever the kick plate is occluded.
    """

    name = "classical"

    def __init__(self, det_width: int = 640, conf_on: float = 0.55, conf_hold: float = 0.4,
                 geom_smooth: float = 0.5, device: str = "auto", debug_masks: bool = True,
                 use_plate: bool = True):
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
        self.plate = AdPlate() if use_plate else None
        self.gpu_plate = None
        if use_plate and self.device == "cuda":
            from .plate_gpu import GpuAdPlate
            self.gpu_plate = GpuAdPlate(self.plate)
        self.prev_geom: BoardGeometry | None = None
        self.editing = False

    def _reset_temporal(self) -> None:
        self.model.reset()
        if self.plate is not None:
            self.plate.reset()
        if self.gpu_plate is not None:
            self.gpu_plate.reset()

    def reset(self) -> None:
        self.shots.reset()
        self._reset_temporal()
        self.prev_geom = None
        self.editing = False

    # ---- shared analysis (CPU; touches the full frame only through the accessor) ----
    def _front(self, access) -> dict:
        """Stage 1: shot/motion + raw geometry from the thumbnail. Only state touched: ShotTracker.

        Safe to run one frame ahead of ``_back`` in another thread (see ``process_gpu_stream``).
        """
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        w, h = access.width, access.height
        small = access.small(self.det_width)
        cut, (dx, dy), _ = self.shots.update(small, (w, h))
        t["shot"] = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        g = detect_board(np.empty((h, w, 0), np.uint8), self.det_width, small=small)
        t["geometry"] = (time.perf_counter() - t1) * 1e3
        return {"cut": cut, "dx": dx, "dy": dy, "g": g, "t": t}

    def _analyze(self, access, t: dict, t0: float, front: dict | None = None):
        f = front if front is not None else self._front(access)
        t.update(f["t"])
        w = access.width
        cut, dx, dy, g = f["cut"], f["dx"], f["dy"], f["g"]
        if cut:
            self._reset_temporal()
            self.prev_geom = None
            self.editing = False
        conf = g.confidence if g is not None else 0.0
        threshold = self.conf_hold if self.editing else self.conf_on
        if g is None or conf < threshold:
            self.editing = False
            self.prev_geom = None
            self._reset_temporal()
            return None, conf, cut
        if self.prev_geom is not None and self.geom_smooth > 0:
            g = self._temporal_blend(g, self.prev_geom, dx, dy, w)
        t2 = time.perf_counter()
        fg_strip, warm = None, True
        strip = None
        raw_occ = kickplate_occlusion(access, g)
        if self.plate is not None:
            wide_cols, occ = keep_columns(access, g, occ=raw_occ)
            # columns where something may stand in front of the board: crossing the kick plate
            # (bottom edge) or the cap rail (top edge; raised sticks, gloves, heads)
            top_occ = caprail_occlusion(access, g)
            narrow_cols, _ = keep_columns(access, g, margin_frac=0.0, min_margin=2, occ=raw_occ | top_occ,
                                          gap_frac=2.0)
            excl = narrow_cols[g.x0:g.x1]
            if self.gpu_plate is not None and isinstance(access, GpuFrame):
                strip_t = access.sample_strip_t(g, PLATE_ROWS)
                fg_strip, warm = self.gpu_plate.update(strip_t, g.x0, dx, exclude_cols=excl)
                k = PLATE_ROWS // STRIP_ROWS
                strip = strip_t.reshape(3, STRIP_ROWS, k, -1).mean(2).permute(1, 2, 0).cpu().numpy()
            else:
                strip = access.sample_strip(g, PLATE_ROWS)
                fg_strip, warm = self.plate.update(strip, g.x0, dx, exclude_cols=excl)
            # With a warm plate the key decides inside occluded columns as well: there it uses a
            # stricter threshold with no misalignment tolerance, and plate pixels never seen without
            # the occluder are always kept. Cold plate: wide whole-column blocks, as before.
            keep_cols = np.zeros_like(wide_cols) if warm else wide_cols
        else:
            keep_cols, occ = keep_columns(access, g, occ=raw_occ)
        t["foreground"] = (time.perf_counter() - t2) * 1e3
        self.prev_geom = g
        if not warm:
            # lock-on: the key is not trustworthy yet, show the original (bounded by plate.warm_frames)
            self.editing = True
            return None, conf, cut
        t3 = time.perf_counter()
        field = self.model.update(access, g, keep_cols=keep_cols, shift_x=dx, strip=strip)
        t["board_model"] = (time.perf_counter() - t3) * 1e3
        self.editing = True
        return {"g": g, "keep_cols": keep_cols, "occ": occ, "field": field, "shift": (dx, dy),
                "fg_strip": fg_strip}, conf, cut

    def _result(self, out, a: dict, conf: float, cut: bool, t: dict, t0: float, shape) -> FrameResult:
        t["total"] = (time.perf_counter() - t0) * 1e3
        g, keep_cols = a["g"], a["keep_cols"]
        board = fg = None
        if self.debug_masks:
            board = g.band_mask(shape)
            fg = board.copy()
            fg[:, ~keep_cols] = 0
        return FrameResult(
            output=out, edited=True, confidence=conf, board_mask=board, foreground_mask=fg,
            shot_cut=cut, timings_ms=t,
            debug={"geometry": g, "occluded_cols": a["occ"], "keep_cols": keep_cols, "shift": a["shift"],
                   "fg_strip": a["fg_strip"]},
        )

    def process(self, frame: np.ndarray) -> FrameResult:
        """BGR numpy frame in, BGR numpy frame out (compositing on the GPU when available)."""
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        a, conf, cut = self._analyze(CpuFrame(frame), t, t0)
        if a is None:
            t["total"] = (time.perf_counter() - t0) * 1e3
            return FrameResult(output=frame, edited=False, confidence=conf, shot_cut=cut, timings_ms=t)
        g = a["g"]
        t4 = time.perf_counter()
        if self.compositor is not None:
            fg_gpu = self.compositor.upload(frame)
            t["upload"] = (time.perf_counter() - t4) * 1e3
            t5 = time.perf_counter()
            out_gpu, _ = self.compositor.composite(fg_gpu, g.x0, g.board_top, g.kick_top, a["field"], a["keep_cols"],
                                                   fg_strip=a["fg_strip"])
            t["composite"] = (time.perf_counter() - t5) * 1e3
            t6 = time.perf_counter()
            out = self.compositor.download(out_gpu)
            t["download"] = (time.perf_counter() - t6) * 1e3
        else:
            keep = np.zeros(frame.shape[:2], np.uint8)
            keep[:, a["keep_cols"]] = 255
            out, _ = render(frame, g, a["field"], keep, fg_strip=a["fg_strip"])
            t["composite"] = (time.perf_counter() - t4) * 1e3
        return self._result(out, a, conf, cut, t, t0, frame.shape[:2])

    def process_gpu(self, frame_rgb, _front: dict | None = None, _access: GpuFrame | None = None) -> FrameResult:
        """RGB uint8 HxWx3 CUDA tensor in (decoder layout), RGB CUDA tensor out. Never downloads the frame."""
        if self.compositor is None:
            raise RuntimeError("process_gpu needs the CUDA device")
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        access = _access if _access is not None else GpuFrame(frame_rgb)
        a, conf, cut = self._analyze(access, t, t0, front=_front)
        if a is None:
            t["total"] = (time.perf_counter() - t0) * 1e3
            return FrameResult(output=frame_rgb, edited=False, confidence=conf, shot_cut=cut, timings_ms=t)
        g = a["g"]
        t5 = time.perf_counter()
        out, _ = self.compositor.composite(frame_rgb, g.x0, g.board_top, g.kick_top, a["field"], a["keep_cols"], rgb=True,
                                           fg_strip=a["fg_strip"])
        t["composite"] = (time.perf_counter() - t5) * 1e3
        return self._result(out, a, conf, cut, t, t0, (access.height, access.width))

    def process_gpu_stream(self, frames: Iterable) -> Iterator[tuple[object, FrameResult]]:
        """Pipelined ``process_gpu`` over an iterable of RGB CUDA tensors; yields (input, result).

        Stage 1 (shot + geometry, CPU on a thumbnail) of frame N+1 runs in a worker thread while
        stage 2 (key, board model, composite) of frame N runs here. Output is identical to calling
        ``process_gpu`` frame by frame; adds one frame of latency.
        """
        if self.compositor is None:
            raise RuntimeError("process_gpu_stream needs the CUDA device")
        it = iter(frames)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cleanfeed-front") as ex:
            def submit(fr):
                acc = GpuFrame(fr)
                return fr, acc, ex.submit(self._front, acc)
            try:
                pending = submit(next(it))
            except StopIteration:
                return
            for nxt in it:
                fr, acc, fut = pending
                front = fut.result()            # front of N must finish before front of N+1 (ShotTracker order)
                pending = submit(nxt)
                yield fr, self.process_gpu(fr, _front=front, _access=acc)
            fr, acc, fut = pending
            yield fr, self.process_gpu(fr, _front=fut.result(), _access=acc)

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
