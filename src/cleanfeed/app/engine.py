"""Playback engine: decode -> process (owns the one pipeline / GPU) -> prepare -> display.

Qt-free on purpose. Three worker threads, joined by small bounded queues:

* decode:  GPU-resident NVDEC (``cleanfeed.gpu_video``, RGB CUDA tensors) when available, else the
           FFmpeg pipe reader (BGR numpy).
* process: ``pipeline.process_gpu`` / ``pipeline.process``. Frames that could not be shown on time
           anyway are skipped here (counted as dropped) so the GPU never works on stale frames.
* prepare: builds the one image the display needs (processed, original or side-by-side; composed
           on the GPU in the resident path) and downloads it once.

The GUI calls ``tick()`` from a precise timer; it returns the frame due on screen now according to
the master clock (the audio device when the file has audio, else a wall clock).
"""

from __future__ import annotations

import os
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field

import numpy as np

from .audio import WallClock, make_clock
from .compose import compose_sbs_np, compose_sbs_torch, edit_overlay_rgba
from .modes import Quality, View, apply_mode, build_pipeline
from .scheduler import Frame, FrameScheduler, RollingWindow, should_skip_processing
from .sources import FileSource

DECODE_QUEUE = 2
PROCESSED_QUEUE = 2
READY_QUEUE = 2
SCHEDULER_DEPTH = 3


@dataclass
class Stats:
    proc_fps: float = 0.0
    display_fps: float = 0.0
    proc_ms_p50: float | None = None
    prep_ms_p50: float | None = None
    e2e_ms_p50: float | None = None
    av_offset_ms_p50: float | None = None
    dropped_total: int = 0
    dropped_recent: int = 0
    stage_ms: dict[str, float] = field(default_factory=dict)


def _put(q: queue.Queue, item, alive) -> bool:
    """Blocking put that gives up when ``alive()`` turns false (seek or shutdown)."""
    while True:
        try:
            q.put(item, timeout=0.05)
            return True
        except queue.Full:
            if not alive():
                return False


def _drain(q: queue.Queue) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


class PlaybackEngine:
    def __init__(self, enable_audio: bool = True, device: str = "auto", gpu_resident: bool | None = None):
        self.enable_audio = enable_audio
        self.device_request = device
        if gpu_resident is None:
            gpu_resident = os.environ.get("CLEANFEED_GPU_RESIDENT", "1") != "0"
        self._allow_resident = gpu_resident
        self.source: FileSource | None = None
        self.clock: object = WallClock()
        self.scheduler = FrameScheduler(1 / 60)
        self.decode_q: queue.Queue[Frame] = queue.Queue(DECODE_QUEUE)
        self.proc_q: queue.Queue[Frame] = queue.Queue(PROCESSED_QUEUE)
        self.ready_q: queue.Queue[Frame] = queue.Queue(READY_QUEUE)
        self.gen = 0
        self._eos: dict[int, float] = {}            # generation -> last pts decoded
        self._shutdown = threading.Event()
        # settings, read by the workers on every frame
        self.cleanfeed_on = True
        self.view = View.PROCESSED
        self.peek = False
        self.mode = Quality.QUALITY
        self.diagnostics = False
        # set by the processing thread once the engine is up
        self.pipe = None
        self.device = "starting"
        self.resident = False                       # GPU-resident decode + processing path in use
        self.pipeline_name = ""
        self.pipeline_error: str | None = None
        self.decode_error: str | None = None
        self.pipeline_ready = threading.Event()
        self._est_proc_s = 0.015
        self.proc_skipped = 0
        self.prep_dropped = 0
        self._threads = [threading.Thread(target=self._process_loop, daemon=True, name="cleanfeed-process"),
                         threading.Thread(target=self._prepare_loop, daemon=True, name="cleanfeed-prepare")]
        for t in self._threads:
            t.start()
        # GUI-thread statistics (last 2 s)
        self.win_proc_ms = RollingWindow(2.0)
        self.win_prep_ms = RollingWindow(2.0)
        self.win_processed = RollingWindow(2.0)
        self.win_presented = RollingWindow(2.0)
        self.win_e2e = RollingWindow(2.0)
        self.win_offset = RollingWindow(2.0)
        self.win_dropped = RollingWindow(2.0)
        self.last_stage_ms: dict[str, float] = {}
        self._counted_drops = 0
        self.current: Frame | None = None
        self._resume_t = 0.0                        # frames decoded before this (while paused) skip e2e stats
        self.finished = False
        self.log: list[dict] | None = None          # set to a list to record every present (measurements)

    # ---------------------------------------------------------------------------------- lifecycle
    def open(self, path: str) -> FileSource:
        src = FileSource(path)                       # raises SourceError with a calm message
        self.gen += 1                                # stop the old decoder before switching source
        self.clock.close()
        self.source = src
        self.scheduler = FrameScheduler(src.frame_duration)
        self.clock = make_clock(path, src.has_audio, self.enable_audio)
        self.proc_skipped = self.prep_dropped = self._counted_drops = 0
        for w in (self.win_proc_ms, self.win_prep_ms, self.win_processed, self.win_presented, self.win_e2e,
                  self.win_offset, self.win_dropped):
            w.clear()
        self.current = None
        self.seek(0.0, playing=False)
        return src

    def close(self) -> None:
        self._shutdown.set()
        self.gen += 1
        self.clock.close()
        for t in self._threads:
            t.join(timeout=3)

    # --------------------------------------------------------------------------------- transport
    @property
    def playing(self) -> bool:
        return bool(getattr(self.clock, "playing", False))

    @property
    def duration(self) -> float:
        return (self.source.duration or 0.0) if self.source else 0.0

    def position(self) -> float:
        return self.clock.position()

    def play(self) -> None:
        if self.source is None:
            return
        if self.finished:
            self.seek(0.0, playing=True)
            return
        self._resume_t = time.perf_counter()
        self.clock.play()

    def pause(self) -> None:
        self.clock.pause()

    def toggle_play(self) -> None:
        self.pause() if self.playing else self.play()

    def seek(self, t: float, playing: bool | None = None) -> None:
        """Restart decoding at ``t`` (snapped to the frame grid); the pipeline resets on the new generation."""
        if self.source is None:
            return
        playing = self.playing if playing is None else playing
        fps = float(self.source.fps)
        last = max(0.0, (self.duration or 0.0) - 1.0 / fps)
        t = round(min(max(0.0, t), last) * fps) / fps
        self.gen += 1
        for q in (self.decode_q, self.proc_q, self.ready_q):
            _drain(q)
        self.scheduler.clear()
        self.finished = False
        self._resume_t = time.perf_counter()
        self.clock.start(t, playing)
        threading.Thread(target=self._decode_loop, args=(self.gen, self.source, t), daemon=True,
                         name=f"cleanfeed-decode-{self.gen}").start()

    def refresh(self) -> None:
        """Re-decode the frame on screen (e.g. view or CleanFeed changed while paused)."""
        if self.source is not None:
            self.seek(self.current.pts if self.current else self.position())

    # ------------------------------------------------------------------------------------ workers
    def wanted_content(self, has_result: bool) -> str:
        if self.peek or self.view == View.ORIGINAL:
            return View.ORIGINAL
        if self.view == View.SIDE_BY_SIDE:
            return View.SIDE_BY_SIDE
        return View.PROCESSED if has_result else View.ORIGINAL

    def _decode_loop(self, gen: int, source: FileSource, start: float) -> None:
        self.pipeline_ready.wait()
        if gen != self.gen:
            return
        alive = lambda: gen == self.gen and not self._shutdown.is_set()  # noqa: E731
        last_pts, reader = start, None
        try:
            if self.resident:
                from ..gpu_video import GpuVideoReader

                fps = float(source.fps)
                first = round(start * fps)
                reader = GpuVideoReader(source.path, start_frame=first)
                frames = ((first + i, (first + i) / fps, f) for i, f in enumerate(reader))
            else:
                reader = source.open(start)
                frames = iter(reader)
            for idx, pts, data in frames:
                if not alive():
                    break
                item = Frame(idx, pts, data, t_decoded=time.perf_counter(), generation=gen)
                last_pts = pts
                if not _put(self.decode_q, item, alive):
                    break
            else:
                self._eos[gen] = last_pts
        except Exception:
            self.decode_error = traceback.format_exc()
            self._eos[gen] = last_pts
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass

    def _process_loop(self) -> None:
        try:
            self.pipe = build_pipeline(self.mode, self.device_request, debug_masks=self.diagnostics)
            self.device = getattr(self.pipe, "device", "cpu")
            self.pipeline_name = getattr(self.pipe, "name", "")
            if self._allow_resident and self.device == "cuda" and hasattr(self.pipe, "process_gpu"):
                try:
                    from .. import gpu_video

                    self.resident = gpu_video.available()
                except Exception:
                    self.resident = False
        except Exception:
            self.pipeline_error = traceback.format_exc()
            self.device = "unavailable"
        self.pipeline_ready.set()
        applied_mode, pipe_gen, was_processing = self.mode, -1, False
        while not self._shutdown.is_set():
            try:
                item = self.decode_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item.generation != self.gen:
                continue
            need = (self.pipe is not None and self.cleanfeed_on
                    and (self.view != View.ORIGINAL or self.peek))
            if need:
                reset = item.generation != pipe_gen or not was_processing
                if applied_mode != self.mode:
                    apply_mode(self.pipe, self.mode)
                    applied_mode, reset = self.mode, True
                if reset:
                    self.pipe.reset()
                    pipe_gen = item.generation
                self.pipe.debug_masks = self.diagnostics
                if should_skip_processing(item.pts, self.clock.position(), self._est_proc_s,
                                          0.25 * self.scheduler.frame_duration, self.playing):
                    self.proc_skipped += 1
                    continue
                try:
                    item.result = self.pipe.process_gpu(item.data) if self.resident else self.pipe.process(item.data)
                except Exception:
                    self.pipeline_error = traceback.format_exc()
                    item.result = None
                    self.pipe.reset()
                if item.result is not None:
                    self._est_proc_s = 0.8 * self._est_proc_s + 0.2 * item.result.timings_ms.get("total", 0.0) / 1e3
            was_processing = need
            item.t_processed = time.perf_counter()
            _put(self.proc_q, item, lambda it=item: it.generation == self.gen and not self._shutdown.is_set())

    def _prepare_loop(self) -> None:
        pinned = None
        while not self._shutdown.is_set():
            try:
                item = self.proc_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item.generation != self.gen:
                continue
            if self.playing and self.clock.position() > item.pts + self.scheduler.max_late:
                self.prep_dropped += 1
                continue
            result = item.result
            content = self.wanted_content(result is not None)
            processed = result.output if result is not None else item.data
            src = {View.ORIGINAL: item.data, View.PROCESSED: processed}.get(content)
            try:
                if self.resident:
                    import torch

                    img = compose_sbs_torch(item.data, processed) if src is None else src
                    if pinned is None or tuple(pinned.shape) != tuple(img.shape):
                        pinned = torch.empty(tuple(img.shape), dtype=torch.uint8, pin_memory=True)
                    pinned.copy_(img, non_blocking=True)
                    torch.cuda.current_stream().synchronize()
                    item.image, item.fmt = pinned.numpy().copy(), "RGB"
                else:
                    item.image = compose_sbs_np(item.data, processed) if src is None else np.asarray(src)
                    item.fmt = "BGR"
            except Exception:
                self.pipeline_error = traceback.format_exc()
                continue
            if self.diagnostics and result is not None and result.board_mask is not None:
                item.meta["edit_rgba"] = edit_overlay_rgba(result.board_mask, result.foreground_mask)
            item.content = content
            item.meta["right"] = "off" if result is None else ("on" if result.edited else "bypass")
            item.meta["shape"] = item.image.shape[:2]
            item.data = None                          # release the decoded frame (GPU memory)
            if result is not None:
                result.output = None
            item.t_ready = time.perf_counter()
            _put(self.ready_q, item, lambda it=item: it.generation == self.gen and not self._shutdown.is_set())

    # ---------------------------------------------------------------------------------------- GUI
    def tick(self) -> Frame | None:
        """Called from the GUI timer. Returns a new frame to present, or None to keep the current one."""
        if self.source is None:
            return None
        now = time.perf_counter()
        while len(self.scheduler) < SCHEDULER_DEPTH:
            try:
                item = self.ready_q.get_nowait()
            except queue.Empty:
                break
            if item.generation != self.gen:
                continue
            self.scheduler.push(item)
            if item.result is not None and "total" in item.result.timings_ms:
                self.win_proc_ms.add(item.t_processed, item.result.timings_ms["total"])
                self.win_processed.add(item.t_processed)
                self.last_stage_ms = dict(item.result.timings_ms)
            self.win_prep_ms.add(item.t_ready, (item.t_ready - item.t_processed) * 1e3)
        clock = self.clock.position()
        show, _ = self.scheduler.pick(clock)
        total = self.dropped_total
        if total > self._counted_drops:
            self.win_dropped.add(now, total - self._counted_drops)
            self._counted_drops = total
        eos = self._eos.get(self.gen)
        if (show is None and eos is not None and not len(self.scheduler) and self.ready_q.empty()
                and self.proc_q.empty() and self.decode_q.empty() and clock >= eos + self.scheduler.frame_duration):
            if self.playing:
                self.clock.pause()
            self.finished = True
        if show is not None:
            self.current = show
        return show

    def on_presented(self, frame: Frame, t_present: float) -> None:
        """The display reports when a frame was actually painted."""
        if frame.meta.get("presented"):
            return
        frame.meta["presented"] = True
        clock = self.clock.position()
        self.win_presented.add(t_present)
        if frame.t_decoded >= self._resume_t:
            self.win_e2e.add(t_present, (t_present - frame.t_decoded) * 1e3)
        if self.playing:
            self.win_offset.add(t_present, (clock - frame.pts) * 1e3)
        if self.log is not None:
            self.log.append({"index": frame.index, "pts": frame.pts, "clock": clock, "t": t_present,
                             "e2e_ms": (t_present - frame.t_decoded) * 1e3 if frame.t_decoded >= self._resume_t else None,
                             "proc_ms": frame.result.timings_ms.get("total") if frame.result else None,
                             "prep_ms": (frame.t_ready - frame.t_processed) * 1e3,
                             "playing": self.playing})

    @property
    def dropped_total(self) -> int:
        return self.scheduler.dropped + self.proc_skipped + self.prep_dropped

    def stats(self) -> Stats:
        now = time.perf_counter()
        return Stats(
            proc_fps=self.win_processed.rate(now),
            display_fps=self.win_presented.rate(now),
            proc_ms_p50=self.win_proc_ms.percentile(now, 50),
            prep_ms_p50=self.win_prep_ms.percentile(now, 50),
            e2e_ms_p50=self.win_e2e.percentile(now, 50),
            av_offset_ms_p50=self.win_offset.percentile(now, 50),
            dropped_total=self.dropped_total,
            dropped_recent=int(self.win_dropped.total(now)),
            stage_ms=self.last_stage_ms,
        )
