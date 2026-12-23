"""Pipelines. ``build_default`` is what the app, CLI, benchmarks and acceptance tests use."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace

import cv2
import numpy as np

from . import gpu
from .amber import separate_amber
from .api import FrameResult
from .badge import clear_badge
from .close import CloseOutline
from .crossing import protect_crossings, white_helmets
from .deglint import Observation, resolve
from .foreground import caprail_occlusion, keep_columns, kickplate_occlusion
from .frames import CpuFrame, GpuFrame
from .fringe import refine
from .geometry import BoardGeometry, detect_board, plausible, yellow_mask
from .glass import GlassTracker, paint, panel_patch
from .glass_start import GlassStart
from .goal_frame import goal_frame, goal_posts
from .goal_text import clear_goal_text
from .guard import ForegroundGuard
from .headink import HeadInk
from .ice import IceCleaner, paint_ice
from .ice_window import IceFrame, IceWindow
from .net_type import clear_net_type
from .photograph import bridge_photo, protect_photo
from .plate import PLATE_ROWS, AdPlate
from .printmem import shade
from .reconstruct import STRIP_ROWS, BoardModel, render
from .rink_lines import find_lines, protect_paint
from .scorebug import ScorebugTracker
from .script_ink import clear_script
from .shots import ShotTracker
from .steady import BoardHistory, BoardLock
from .visor import seal_visor
from .wave_badge import clear_wave
from .whip import protect_pan

# Boards that grow by more than this from one picture to the next are a mistake,
# unless they stay that tall for a while.
LEAP, BELIEVE = 1.25, 8

# Each pipeline may have only one surface task in flight. A separate pool
# avoids deadlocks with nested reference searches in the ice tracker.
_SURFACES = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cleanfeed-surfaces")


def _track_surfaces(tracker, glass, small, g, w, dx, dy, boxes, exporting=False):
    """Read only the thumbnail and geometry. Never access a decoder frame."""
    t = {}
    t2 = time.perf_counter()
    patches = []
    ice = []
    if tracker is not None:
        if exporting and isinstance(tracker, IceCleaner):
            ice = tracker.update(small, g, w, boxes, exporting=True)
        else:
            ice = tracker.update(small, g, w, boxes)
        t["ice_track"] = (time.perf_counter() - t2) * 1e3
        t2 = time.perf_counter()
    if glass is not None:
        panels = glass.update(small, g, w, dx, dy, boxes)
        for panel in panels:
            patch = panel_patch(small, panel, w / small.shape[1], boxes)
            if patch is not None:
                patches.append(patch)
        t["glass"] = (time.perf_counter() - t2) * 1e3
    return ice, patches, t


def _ice_rail(previous, front, following, width):
    """Recover the ice boundary for one missing detection during a board graphic.

    The neighbouring rails must agree in this frame's coordinates, and actual
    yellow paint must still be visible across the image. Never infer a board
    surface or a foreground mask from these rails.
    """
    nxt = following["g"]
    if (front["cut"] or following["cut"] or nxt is None or previous is None
            or min(previous.confidence, nxt.confidence) < .85
            or min(previous.width, nxt.width) < .65 * width):
        return None
    for f in (front, following):
        if abs(f["dx"]) > .018 * width or abs(f["dy"]) > .009 * width:
            return None
    a = previous.shifted(front["dx"], front["dy"], width=width)
    b = nxt.shifted(-following["dx"], -following["dy"], width=width)
    lo, hi = max(a.x0, b.x0), min(a.x1, b.x1)
    if hi - lo < .89 * max(a.width, b.width):
        return None
    left, right = slice(lo - a.x0, hi - a.x0), slice(lo - b.x0, hi - b.x0)
    small = front["small"]
    scale = small.shape[1] / width
    for edge in ("kick_top", "kick_bottom"):
        gap = getattr(a, edge)[left] - getattr(b, edge)[right]
        if np.percentile(np.abs(gap), 90) * scale > 1.8:
            return None
    top = (a.kick_top[left] + b.kick_top[right]) * .5
    bottom = (a.kick_bottom[left] + b.kick_bottom[right]) * .5
    x = np.minimum((np.arange(lo, hi) * scale).astype(int), small.shape[1] - 1)
    y = np.rint((top + bottom) * (.5 * scale)).astype(int)
    if y.min() < 0 or y.max() >= len(small):
        return None
    visible = yellow_mask(small)[y, x] != 0
    if visible.mean() < .58 or any(part.mean() < .27 for part in np.array_split(visible, 3)):
        return None
    return BoardGeometry(lo, hi, top, bottom, a.board_top[left], visible, .86)


def _cap_jump(g, prev, dx, dy):
    """A partial one-board upward jump preceded by the actual observed rail."""
    if g.width < 120 or g.kick_top.min() > prev.kick_top.max() + dy:
        return False
    j = np.arange(0, g.width, 8)
    k = j + g.x0 - round(dx) - prev.x0
    valid = (k >= 0) & (k < prev.width)
    if valid.mean() < .74:
        return False
    j, k = j[valid], k[valid]
    old = prev.kick_top[k]
    height = old - prev.board_top[k]
    displacement = (old + dy - g.kick_top[j]) / np.maximum(1., height)
    near = (displacement > .74) & (displacement < 1.47)
    return near.mean() > .055 and np.mean(abs(displacement) < .22) > .23


def _retry_plate(g, prev, small, width, dx, dy):
    """Look for new evidence around a moving rail when the global fit fails.

    A yellow logo on the ice may dominate the unconstrained detector. The
    prior bounds the search only. Both edges must be independently observed
    in the current picture. A missing or contradictory rail still fails open.
    """
    # A blue or red line near the image edge can split the yellow track.
    # Retry a shortened, previously full-width board only when we can
    # independently recover more of the rail from this picture.
    clipped = (g is not None and prev.width >= .97 * width
               and .80 * prev.width < g.width < .94 * width and abs(dx) < .025 * width)
    if (prev.width < width * .62 or prev.confidence < .80 or abs(dx) > width * .065
            or abs(dy) > width * .035
            or (g is not None and g.width > .8 * prev.width and g.confidence >= .55
                and not clipped and not _cap_jump(g, prev, dx, dy))):
        return g
    h, w = small.shape[:2]
    scale = w / width
    x = (np.arange(w) + .5) / scale - .5 - dx - prev.x0
    ok = (x >= 0) & (x < prev.width)
    indices = x.round().astype(int).clip(0, prev.width - 1)
    top = prev.kick_top[indices] + dy
    bot = prev.kick_bottom[indices] + dy
    height = prev.kick_top[indices] - prev.board_top[indices]
    margin = np.maximum(3., .29 * height * scale)
    sy = np.arange(h)[:, None]
    keep = ok & (sy >= top * scale - margin) & (sy <= bot * scale + margin)
    candidate = detect_board(np.empty((round(h / scale), width, 0), np.uint8),
                             w, small=small, search=keep.astype(np.uint8) * 255)
    if (candidate is None or candidate.confidence < .81 or candidate.width < .80 * prev.width
            or (clipped and candidate.width < g.width + .03 * width)
            or candidate.evidence.mean() < .52):
        return g
    j = np.arange(0, candidate.width, 5)
    old = j + candidate.x0 - round(dx) - prev.x0
    valid = (old >= 0) & (old < prev.width)
    old, j = old[valid], j[valid]
    if len(old) < 20:
        return g
    size = prev.kick_top[old] - prev.board_top[old]
    shift = candidate.kick_top[j] - prev.kick_top[old] - dy
    dh = candidate.kick_top[j] - candidate.board_top[j] - size
    if np.mean((abs(shift) < .17 * size) & (abs(dh) < .20 * size)) < .79:
        return g
    return candidate


def _bridge_rail_spikes(g, previous, dx, dy, width):
    """Bridge a short false excursion between two agreeing visible rails.

    In a tight turn, gold in a graphic can replace the kickplate in the
    detection and pull both edges upwards by an entire board height. Use
    the prior only to reject that outlier. The replacement is interpolated
    between two supported runs from this picture.
    """
    if (g.width < .6 * width or min(g.confidence, previous.confidence) < .72
            or abs(dx) > width * .036 or abs(dy) > width * .022):
        return g
    height = g.kick_top - g.board_top
    h = np.median(height[::13])
    if h < .032 * width or np.ptp(g.kick_top) < .055 * width:
        return g
    left = max(0, previous.x0 + round(dx) - g.x0)
    right = min(g.width, previous.x1 + round(dx) - g.x0)
    if right - left < .8 * g.width:
        return g
    j = left + g.x0 - round(dx) - previous.x0
    prev = previous.kick_top[j:j+right-left]
    diff = g.kick_top[left:right] - prev - dy
    diff -= np.median(diff[::9])
    jump = np.abs(diff) > .20 * h
    if not jump.any() or jump.mean() > .18 or (np.abs(diff) < .10 * h).mean() < .76:
        return g
    margin = int(round(.30 * h))
    bad = cv2.dilate(jump.view(np.uint8)[None], np.ones((1, 2*margin+1), np.uint8))[0]
    starts = np.flatnonzero(np.diff(np.r_[0, bad, 0].astype(np.int16))).reshape(-1, 2)
    result = None
    for lo, hi in starts:
        if lo < 5 or hi >= len(bad)-5 or hi-lo > min(.18 * g.width, 3.5*h):
            continue
        a, b = left + lo - 1, left + hi
        # Seek a measured rail on both sides outside the obstruction.
        a0 = max(0, a - int(.64 * h))
        b1 = min(g.width, b + int(.64 * h))
        start = np.flatnonzero(g.evidence[a0:a+1])
        stop = np.flatnonzero(g.evidence[b:b1])
        if len(start) < 3 or len(stop) < 3:
            continue
        a = a0 + start[-1]
        b += stop[0]
        if abs(height[a] - height[b]) > .24*h:
            continue
        if abs(g.kick_top[a] - g.kick_top[b]) > .63 * (b-a):
            continue
        if result is None:
            result = BoardGeometry(g.x0, g.x1, g.kick_top.copy(), g.kick_bottom.copy(),
                                   g.board_top.copy(), g.evidence.copy(), g.confidence)
        for field in (result.kick_top, result.kick_bottom, result.board_top):
            field[a:b+1] = np.linspace(field[a], field[b], b-a+1)
        result.evidence[a+1:b] = False
    return g if result is None else result


def _recover_rail(g, prev, small, width, dx, dy):
    """Reject a row of lettering masquerading as the cap during a zoom.

    Only try a second fit when board height collapses above an otherwise
    stationary kickplate. Re-detect from current pixels, then require a
    continuous dark-to-light step near the previous cap. Never reuse a mask.
    """
    if (g.width < .55 * width or min(g.confidence, prev.confidence) < .8
            or abs(dx) > .035 * width or abs(dy) > .018 * width):
        return g
    h = g.kick_top[::12] - g.board_top[::12]
    prior_h = prev.kick_top[::12] - prev.board_top[::12]
    if h.mean() >= .68 * prior_h.mean():
        return g
    x = np.arange(g.x0, g.x1, 4)
    old = x - round(dx) - prev.x0
    ok = (old >= 0) & (old < prev.width)
    if ok.mean() < .88:
        return g
    x, old = x[ok], old[ok]
    kick_drift = g.kick_top[x - g.x0] - prev.kick_top[old] - dy
    if np.percentile(abs(kick_drift), 80) > .10 * prior_h.mean():
        return g
    scale = small.shape[1] / width
    candidate = detect_board(np.empty((round(len(small) / scale), width, 0), np.uint8),
                             small.shape[1], small=small, min_ratio=2.5)
    if candidate is None or candidate.confidence < .8:
        return g
    j = x - candidate.x0
    valid = (j >= 0) & (j < candidate.width)
    if valid.mean() < .9:
        return g
    x, old, j = x[valid], old[valid], j[valid]
    top = candidate.board_top[j]
    if np.percentile(abs(top - prev.board_top[old] - dy), 80) > .13 * prior_h.mean():
        return g
    y = np.rint((top + .5) * scale - .5).astype(int)
    xs = np.floor((x + .5) * scale).astype(int)
    yy = (y[None] + np.array([-2, -1, 1, 2])[:, None]).clip(0, len(small)-1)
    gray = cv2.cvtColor(small[yy, xs], cv2.COLOR_BGR2GRAY)
    support = (gray[2:].max(0).astype(int) - gray[:2].min(0)) > 38
    if support.mean() < .53:
        return g
    return candidate


def _outline(a):
    """What the compositor must leave alone. On close boards a finer outline corrects the older one."""
    mask, finer = a["fg_strip"], a.get("finer")
    if mask is None or finer is None:
        return mask
    if a.get("outline") is None:
        outline, more = finer
        keep, found = outline.result()
        times = len(keep) // len(mask)
        a["outline"] = np.repeat(mask, times, 0) & keep | found | np.repeat(more, times, 0)
    return a["outline"]


class ClassicalPipeline:
    """Baseline A: kick-plate geometry + kick-plate occlusion keep-mask + smooth white board field.

    Safety rules: bypass (bit-exact passthrough) when geometry confidence is low; never blend
    geometry across a detected cut; keep whole board columns wherever the kick plate is occluded.
    """

    name = "classical"

    def __init__(self, det_width: int = 640, conf_on: float = 0.55, conf_hold: float = 0.4,
                 geom_smooth: float = 0.5, device: str = "auto", debug_masks: bool = True,
                 use_plate: bool = True, use_guard: bool = False, clean_glass: bool = False,
                 ice_profile: str | None = None):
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
        self.guard = ForegroundGuard(self.device == "cuda") if use_guard else None
        self.close = CloseOutline(self.device == "cuda") if use_guard else None
        self.glass = GlassTracker() if use_guard and clean_glass else None
        self.ice = IceCleaner.load(ice_profile) if ice_profile is not None else None
        self.graphics = ScorebugTracker()
        self.history = BoardHistory()
        self.lettering = HeadInk()
        self.lock = BoardLock()
        if use_guard:
            self.name = f"guard-{self.device}"
        self.plate = AdPlate() if use_plate and not use_guard else None
        self.gpu_plate = None
        if self.plate is not None and self.device == "cuda":
            from .plate_gpu import GpuAdPlate
            self.gpu_plate = GpuAdPlate(self.plate)
        self.prev_geom: BoardGeometry | None = None
        self.tall, self.doubts = 0., 0   # last height believed, consecutive pictures with a very different one
        self.editing = False

    def _reset_temporal(self) -> None:
        self.model.reset()
        self.history.reset()
        self.lettering.reset()
        if self.ice is not None:
            self.ice.reset()
        if self.glass is not None:
            self.glass.reset()
        if self.guard is not None:
            self.guard.reset()
            self.close.reset()
        if self.plate is not None:
            self.plate.reset()
        if self.gpu_plate is not None:
            self.gpu_plate.reset()

    def reset(self) -> None:
        self.shots.reset()
        self.lock.reset()
        self.graphics.reset()
        self._reset_temporal()
        self.tall, self.doubts = 0., 0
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
        boxes = self.graphics.update(small, (w, h), cut) if self.guard is not None else []
        t["shot"] = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        # Boards of one shot shine through people of the other during a dissolve.
        mixing = self.guard is not None and self.shots.mixing
        g = None if mixing else detect_board(np.empty((h, w, 0), np.uint8), self.det_width, small=small)
        if self.guard is not None:
            g = separate_amber(g, small, w)
            if g is not None and not plausible(g):
                g = None
        t["geometry"] = (time.perf_counter() - t1) * 1e3
        return {"cut": cut, "dx": dx, "dy": dy, "g": g, "t": t, "boxes": boxes, "small": small,
                "mixing": mixing}

    def _check_height(self, g: BoardGeometry, prev: BoardGeometry, dx: float) -> BoardGeometry:
        """Keep the last height if the boards seem to leap up into the crowd, or to collapse.

        A wide yellow panel can win the search for the rail, or the kick plate
        itself. The lower edge is still right then. Boards that shrink a little
        too fast do no harm and are accepted, but the height before is not
        forgotten at once.
        """
        now = float(np.median(g.kick_top - g.board_top))
        known = prev.kick_top - prev.board_top
        # Smoothed boards lag behind a fast zoom. Compare the measurements themselves.
        too_tall = now >= LEAP * max(self.tall, float(np.median(known)))
        if self.doubts >= BELIEVE or not (too_tall or now * LEAP <= self.tall):
            self.doubts, self.tall = 0, now
            return g
        self.doubts += 1
        if not too_tall and now > .5 * self.tall:
            return g
        height = np.interp(np.arange(g.x0, g.x1) - dx, np.arange(prev.x0, prev.x1), known)
        top = g.kick_top - height
        return replace(g, board_top=np.maximum(g.board_top, top) if too_tall else top)

    def _analyze(self, access, t: dict, t0: float, front: dict | None = None):
        f = front if front is not None else self._front(access)
        t.update(f["t"])
        w = access.width
        cut, dx, dy, g = f["cut"], f["dx"], f["dy"], f["g"]
        if cut or f.get("mixing"):
            self._reset_temporal()
            self.prev_geom = None
            self.editing = False
        if self.guard is not None and self.prev_geom is not None:
            g = _retry_plate(g, self.prev_geom, f["small"], w, dx, dy)
        conf = g.confidence if g is not None else 0.0
        threshold = self.conf_hold if self.editing else self.conf_on
        detected = g is not None and conf >= threshold
        if not detected and f.get("ice_rail") is not None:
            rail = f["ice_rail"]
            patches = self.ice.update(f["small"], rail, w, f["boxes"])
            if patches:
                self.prev_geom = rail
                return self._ice_only(rail, patches, w, dx, dy), rail.confidence, cut
        settled = self.lock.update(detected, cut) if self.guard is not None else True
        if not detected:
            self.editing = False
            self.prev_geom = None
            self._reset_temporal()
            return None, conf, cut
        if self.prev_geom is None:
            self.tall, self.doubts = float(np.median(g.kick_top - g.board_top)), 0
        elif self.guard is not None:
            g = self._check_height(g, self.prev_geom, dx)
        if self.prev_geom is not None and self.geom_smooth > 0:
            if self.guard is not None:
                g = _recover_rail(g, self.prev_geom, f["small"], w, dx, dy)
                g = _bridge_rail_spikes(g, self.prev_geom, dx, dy, w)
            g = self._temporal_blend(g, self.prev_geom, dx, dy, w)
        t2 = time.perf_counter()
        fg_strip, finer, warm = None, None, True
        strip = None
        if self.guard is not None:
            g = bridge_photo(g, w)
        raw_occ = kickplate_occlusion(access, g)
        patches = []
        ice = []
        protected = None
        task = None
        # Only a calibrated or discovering feed has enough independent work
        # to justify dispatch. Leave the decoder and CUDA calls on this thread.
        if self.ice is not None or self.glass is not None:
            args = (self.ice, self.glass, f["small"], g, w, dx, dy, f["boxes"], f.get("export", False))
            if self.guard is None or self.ice is None:
                ice, patches, durations = _track_surfaces(*args)
                t.update(durations)
                t2 = time.perf_counter()
            else:
                task = _SURFACES.submit(_track_surfaces, *args)
        if self.guard is not None:
            try:
                # The finer outline is drawn on another thread meanwhile.
                close = []
                self.guard.judged = lambda score: close.append(self.close.look(access, g, dx, score))
                strip, fg_strip = self.guard.update(access, g, dx, raw_occ)
                loose = fg_strip
                if close:
                    close.append(self.close.judge(close[0], loose))
                fg_strip = refine(strip, fg_strip, g, raw_occ)
                fg_strip = self.history.update(strip, fg_strip, g, dx, self.guard.score, raw_occ, self.guard.moving)
                if task is not None:
                    start_wait = time.perf_counter()
                    ice, patches, durations = task.result()
                    delay = time.perf_counter() - start_wait
                    t.update(durations)
                    t["surface_wait"] = delay * 1e3
                    t2 += delay
            except BaseException:
                # Leave no worker touching the trackers when the caller
                # resets the pipeline after a foreground error.
                if task is not None:
                    wait((task,))
                raise
            before = fg_strip
            fg_strip = protect_crossings(fg_strip, self.guard.score, raw_occ, strip)
            protected = fg_strip & ~before
            helmets = white_helmets(strip, self.guard.score, raw_occ, g.kick_top - g.board_top)
            if helmets is not None:
                protected |= helmets
                fg_strip = fg_strip | helmets
            if f.get("export") and self.history.previous is not None:
                pixels, gray = self.history.previous[:2]
                fg_strip = self.lettering.update(pixels, gray, before, g.x0, self.history.shift, raw_occ,
                                                 self.guard.score, self.guard.moving, g.board_top, g.kick_top)
                fg_strip |= protected
            else:
                self.lettering.reset()
            fg_strip = protect_photo(strip, fg_strip, raw_occ, self.guard.context, protected, self.guard.moving)
            before_pan = fg_strip
            fg_strip = protect_pan(fg_strip, self.guard.score, raw_occ, strip, g, dx, w)
            protected |= fg_strip & ~before_pan
            fg_strip = clear_badge(fg_strip, strip, g, protected, w)
            fg_strip = clear_script(strip, fg_strip, protected, self.guard.score, self.guard.moving)
            fg_strip = clear_goal_text(strip, fg_strip, self.guard.score, protected)
            fg_strip = clear_net_type(strip, fg_strip, protected, self.guard.score,
                                      self.guard.moving, self.guard.context)
            fg_strip = clear_wave(strip, fg_strip, protected, self.guard.moving)
            before_visor = fg_strip
            fg_strip = seal_visor(strip, before_visor, self.guard.score)
            protected |= fg_strip & ~before_visor
            lines = find_lines(f["small"], g, w)
            protect_paint(strip, fg_strip, protected, lines, g)
            if self.guard.tight is not None:
                # The rules above allow for a loose outline. This one is tight.
                fg_strip = fg_strip & self.guard.tight
                protected &= fg_strip
                self.close.reset()
            else:
                # Painted lines stand as still as print does.
                more = np.zeros_like(fg_strip)
                protect_paint(strip, more, np.zeros_like(fg_strip), lines, g)
                # Some of these lines were only a guess, and the rules above have dropped it.
                lines = self.guard.lines
                more[:, lines] = fg_strip[:, lines]
                finer = self.close.decide(close[-1], fg_strip | loose), more
            # A goal stands still before the boards, so the print memory takes it for print.
            frame_of_goal = goal_frame(strip, self.guard.score, float(np.median(g.kick_top - g.board_top)))
            posts = goal_posts(access, g, self.guard.pixels) if self.guard.tight is not None else None
            for part in (frame_of_goal, posts):
                if part is not None:
                    fg_strip = fg_strip | part
                    protected |= part
                    if finer is not None:
                        more |= part
            for left, top, right, bottom in f["boxes"]:
                j = slice(max(0, left - g.x0), max(0, right - g.x0))
                if np.any(g.board_top[j] < bottom):
                    v = np.arange(len(fg_strip))[:, None] / len(fg_strip)
                    y = g.board_top[j] + v * (g.kick_top[j] - g.board_top[j])
                    region = (y < bottom + 1) & (y > top - 5)
                    fg_strip[:, j] |= region
                    protected[:, j] |= region
                    if finer is not None:
                        more[:, j] |= region
            occ, keep_cols = raw_occ, np.zeros(w, bool)
            warm = settled and (self.prev_geom is not None or f.get("confirmed", False))
            if self.history.preserve_graphic(strip, fg_strip, raw_occ):
                if warm and ice:
                    # An arena graphic such as OVERTIME can fill the entire
                    # board. Keep the presentation and retain independent
                    # locks below the rail through the switch back to ads.
                    self.prev_geom = g
                    self.editing = True
                    t["foreground"] = (time.perf_counter() - t2) * 1e3
                    return self._ice_only(g, ice, w, dx, dy), conf, cut
                warm = False
        elif self.plate is not None:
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
            if ice and f.get("export") and f.get("confirmed_ice"):
                return self._ice_only(g, ice, w, dx, dy), conf, cut
            return None, conf, cut
        t3 = time.perf_counter()
        field = self.model.update(access, g, keep_cols=keep_cols, shift_x=dx, strip=strip, keep=fg_strip)
        if self.guard is not None and self.guard.tight is None:
            # The outline of distant boards already holds faint pucks.
            field = shade(field, self.guard.veil)
        t["board_model"] = (time.perf_counter() - t3) * 1e3
        self.editing = True
        return {"g": g, "keep_cols": keep_cols, "occ": occ, "field": field, "shift": (dx, dy),
                "fg_strip": fg_strip, "finer": finer, "patches": patches, "ice": ice, "protected": protected}, conf, cut

    @staticmethod
    def _ice_only(g, patches, width, dx, dy):
        return {"g": g, "keep_cols": np.ones(width, bool), "occ": ~g.evidence, "field": None,
                "shift": (dx, dy), "fg_strip": None, "finer": None, "patches": [], "ice": patches, "protected": None}

    def _result(self, out, a: dict, conf: float, cut: bool, t: dict, t0: float, shape) -> FrameResult:
        if a["patches"]:
            paint(out, a["patches"], rgb=not isinstance(out, np.ndarray))
        if a["ice"]:
            start = time.perf_counter()
            paint_ice(out, a["ice"], rgb=not isinstance(out, np.ndarray))
            t["ice_composite"] = (time.perf_counter() - start) * 1e3
        t["total"] = (time.perf_counter() - t0) * 1e3
        g, keep_cols = a["g"], a["keep_cols"]
        board = fg = None
        if self.debug_masks:
            board = g.band_mask(shape)
            fg = board.copy()
            fg[:, ~keep_cols] = 0
            if a["fg_strip"] is not None:
                mask = _outline(a)
                if not isinstance(mask, np.ndarray):
                    mask = mask.cpu().numpy()
                y, x = np.nonzero(board)
                j = x - g.x0
                v = (y - g.board_top[j]) / np.maximum(1e-3, g.kick_top[j] - g.board_top[j])
                rows = np.clip((v * len(mask)).astype(int), 0, len(mask) - 1)
                fg[y, x] |= mask[rows, j].astype(np.uint8) * 255
        return FrameResult(
            output=out, edited=True, confidence=conf, board_mask=board, foreground_mask=fg,
            shot_cut=cut, timings_ms=t,
            debug={"geometry": g, "occluded_cols": a["occ"], "keep_cols": keep_cols, "shift": a["shift"],
                   "fg_strip": a["fg_strip"], "glass_panels": len(a["patches"]), "ice_logos": len(a["ice"])},
        )

    def process(self, frame: np.ndarray, _front: dict | None = None) -> FrameResult:
        """BGR numpy frame in, BGR numpy frame out (compositing on the GPU when available)."""
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        analysis = self._analyze(CpuFrame(frame), t, t0, front=_front)
        return self._finish_cpu(frame, t, t0, analysis)

    def _finish_cpu(self, frame, t, t0, analysis):
        a, conf, cut = analysis
        if a is None:
            t["total"] = (time.perf_counter() - t0) * 1e3
            return FrameResult(output=frame, edited=False, confidence=conf, shot_cut=cut, timings_ms=t)
        if a["field"] is None:
            return self._result(frame.copy(), a, conf, cut, t, t0, frame.shape[:2])
        g = a["g"]
        t4 = time.perf_counter()
        if self.compositor is not None:
            fg_gpu = self.compositor.upload(frame)
            t["upload"] = (time.perf_counter() - t4) * 1e3
            t5 = time.perf_counter()
            out_gpu, _ = self.compositor.composite(fg_gpu, g.x0, g.board_top, g.kick_top, a["field"], a["keep_cols"],
                                                   fg_strip=_outline(a))
            t["composite"] = (time.perf_counter() - t5) * 1e3
            t6 = time.perf_counter()
            out = self.compositor.download(out_gpu)
            t["download"] = (time.perf_counter() - t6) * 1e3
        else:
            keep = np.zeros(frame.shape[:2], np.uint8)
            keep[:, a["keep_cols"]] = 255
            out, _ = render(frame, g, a["field"], keep, fg_strip=_outline(a))
            t["composite"] = (time.perf_counter() - t4) * 1e3
        return self._result(out, a, conf, cut, t, t0, frame.shape[:2])

    def process_gpu(self, frame_rgb, _front: dict | None = None, _access: GpuFrame | None = None) -> FrameResult:
        """RGB uint8 HxWx3 CUDA tensor in (decoder layout), RGB CUDA tensor out. Never downloads the frame."""
        if self.compositor is None:
            raise RuntimeError("process_gpu needs the CUDA device")
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        access = _access if _access is not None else GpuFrame(frame_rgb)
        analysis = self._analyze(access, t, t0, front=_front)
        return self._finish_gpu(frame_rgb, t, t0, analysis)

    def _finish_gpu(self, frame_rgb, t, t0, analysis):
        a, conf, cut = analysis
        if a is None:
            t["total"] = (time.perf_counter() - t0) * 1e3
            return FrameResult(output=frame_rgb, edited=False, confidence=conf, shot_cut=cut, timings_ms=t)
        if a["field"] is None:
            return self._result(frame_rgb.clone(), a, conf, cut, t, t0, tuple(frame_rgb.shape[:2]))
        g = a["g"]
        t5 = time.perf_counter()
        out, _ = self.compositor.composite(frame_rgb, g.x0, g.board_top, g.kick_top, a["field"], a["keep_cols"], rgb=True,
                                           fg_strip=_outline(a))
        t["composite"] = (time.perf_counter() - t5) * 1e3
        return self._result(out, a, conf, cut, t, t0, tuple(frame_rgb.shape[:2]))

    def _confirm_start(self, front, following):
        """Let exports avoid a single flash of advertising on acquisition.

        Only the geometry is checked against the next frame. Both the
        foreground and the board surface come from the current picture.
        """
        a, b = front["g"], following["g"]
        if self.guard is None or a is None or b is None or following["cut"]:
            return
        if min(a.confidence, b.confidence) < .8:
            return
        offset = a.x0 - b.x0 + round(following["dx"])
        lo, hi = max(0, -offset), min(a.width, b.width - offset)
        if hi - lo < .82 * max(a.width, b.width):
            return
        for edge in ("kick_top", "board_top"):
            y = getattr(a, edge)[lo:hi] + following["dy"]
            y2 = getattr(b, edge)[lo + offset:hi + offset]
            if np.percentile(abs(y2 - y), 90) > 3.5:
                return
            if edge == "kick_top" and isinstance(self.ice, IceCleaner):
                # A camera change can leave the top of the board ambiguous
                # while the rail that bounds the ice is already stable.
                front["confirmed_ice"] = True
                if not front["boxes"]:
                    front["boxes"] = following["boxes"]
        front["confirmed"] = True
        if not front["boxes"]:
            front["boxes"] = following["boxes"]

    def process_stream(self, frames: Iterable) -> Iterator[tuple[np.ndarray, FrameResult]]:
        """Frame-aligned file export. Check both neighbours before compositing."""
        yield from self._export(self._cpu_inputs(frames), self._finish_cpu)

    def _export(self, inputs, finish):
        # Only the adjacent masks and unmodified strips are compared.
        # Pending frames hold their own geometry, patches and colour field.
        previous = None
        pending = deque()
        window = None
        calibrated = isinstance(self.ice, IceCleaner)
        opening = GlassStart() if isinstance(self.glass, GlassTracker) else None
        for frame, access, front in inputs:
            t = {}
            start = time.perf_counter()
            front["export"] = True
            analysis = self._analyze(access, t, start, front=front)
            a = analysis[0]
            obs = None
            if a is not None and a["fg_strip"] is not None and self.guard is not None and self.history.previous is not None:
                pixels, gray = self.history.previous[:2]
                obs = Observation(pixels, gray, a["fg_strip"], self.history.coords,
                                  self.guard.score, a["occ"], self.guard.moving, a["protected"])
            ready = bool(pending)
            if calibrated:
                if window is None:
                    window = IceWindow(access.width * access.height * 3)
                stamp = time.perf_counter()
                picture = IceFrame(analysis, self.ice, front["small"], front["boxes"], access.width)
                if opening is not None and window.limit >= 10:
                    opening.observe(analysis, self.glass, front["small"], front["boxes"], access.width)
                ready = window.append(picture)
                t["ice_window"] = (time.perf_counter() - stamp) * 1e3
            elapsed = time.perf_counter() - start
            if pending:
                _, times, _, result, here = pending[-1]
                t0 = time.perf_counter()
                refined = resolve(previous, here, obs)
                if refined is not None:
                    result[0]["fg_strip"] = refined
                times["consensus"] = (time.perf_counter() - t0) * 1e3
                previous = here
            pending.append((frame, t, elapsed, analysis, obs))
            if ready:
                fr, times, cost, result, _ = pending.popleft()
                cost += times.get("consensus", 0.) / 1e3
                yield fr, finish(fr, times, time.perf_counter() - cost, result)
        while pending:
            fr, times, cost, result, _ = pending.popleft()
            if window is not None:
                window.finish()
            cost += times.get("consensus", 0.) / 1e3
            yield fr, finish(fr, times, time.perf_counter() - cost, result)

    def _cpu_inputs(self, frames):
        pending = None
        for frame in frames:
            current = self._front(CpuFrame(frame))
            if pending is not None:
                prev, info = pending
                if info["cut"] or self.prev_geom is None:
                    self._confirm_start(info, current)
                elif info["g"] is None and self.ice is not None and self.history.graphic:
                    info["ice_rail"] = _ice_rail(self.prev_geom, info, current, prev.shape[1])
                yield prev, CpuFrame(prev), info
            pending = frame, current
        if pending is not None:
            prev, info = pending
            yield prev, CpuFrame(prev), info

    def process_gpu_stream(self, frames: Iterable, *, confirm_start: bool = False) -> Iterator[tuple[object, FrameResult]]:
        """Pipelined ``process_gpu`` over an iterable of RGB CUDA tensors; yields (input, result).

        Stage 1 (shot + geometry, CPU on a thumbnail) of frame N+1 runs in a worker thread while
        stage 2 (key, board model, composite) of frame N runs here. File exports
        may use the next detection to confirm a newly acquired board.
        """
        if self.compositor is None:
            raise RuntimeError("process_gpu_stream needs the CUDA device")
        inputs = self._gpu_inputs(frames, confirm_start)
        if confirm_start:
            yield from self._export(inputs, self._finish_gpu)
        else:
            for fr, acc, front in inputs:
                yield fr, self.process_gpu(fr, _front=front, _access=acc)

    def _gpu_inputs(self, frames, confirm_start):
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
                if confirm_start and (front["cut"] or self.prev_geom is None):
                    self._confirm_start(front, pending[2].result())
                elif confirm_start and front["g"] is None and self.ice is not None and self.history.graphic:
                    front["ice_rail"] = _ice_rail(self.prev_geom, front, pending[2].result(), acc.width)
                yield fr, acc, front
            fr, acc, fut = pending
            yield fr, acc, fut.result()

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


def build_default(device: str = "auto", debug_masks: bool = True, clean_glass: bool = True,
                  ice_profile: str | None = None) -> ClassicalPipeline:
    return ClassicalPipeline(device=device, debug_masks=debug_masks, use_guard=True, clean_glass=clean_glass,
                             ice_profile=ice_profile)
