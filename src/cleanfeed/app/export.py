"""Export: run the engine over a whole file in a background thread, audio copied from the source.

Same engine and I/O as ``cleanfeed process``: GPU-resident NVDEC -> process_gpu -> NVENC when
available, else FFmpeg pipes with ``pipeline.process``. Progress and cancel are thread-safe.
"""

from __future__ import annotations

import os
import threading
import time
import traceback

from .modes import Quality, build_pipeline


class ExportJob:
    def __init__(self, src: str, out: str, side_by_side: bool = False, mode: Quality = Quality.QUALITY,
                 start: float | None = None, duration: float | None = None, resident: bool | None = None,
                 device: str = "auto"):
        self.src, self.out, self.sbs, self.mode = src, out, side_by_side, mode
        self.start_s, self.duration_s = start, duration
        self.resident = resident
        self.device = device
        self.state = "idle"          # idle | running | done | cancelled | error
        self.message = ""
        self.done_frames = 0
        self.total_frames: int | None = None
        self.proc_ms: list[float] = []
        self.wall_s = 0.0
        self.path_used = ""
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def progress(self) -> float:
        if not self.total_frames:
            return 0.0
        return min(1.0, self.done_frames / self.total_frames)

    def start(self) -> None:
        self.state = "running"
        self._thread = threading.Thread(target=self._run, daemon=True, name="cleanfeed-export")
        self._thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        t0 = time.perf_counter()
        try:
            from ..video import probe

            info = probe(self.src)
            fps = float(info.fps)
            from .sources import FileSource

            src = FileSource(self.src)
            n_total = src.frames
            if self.duration_s:
                n_total = round(self.duration_s * fps)
            elif self.start_s and n_total:
                n_total -= round(self.start_s * fps)
            self.total_frames = n_total
            pipe = build_pipeline(self.mode, self.device, debug_masks=False)
            resident = self.resident
            if resident is None:
                try:
                    from .. import gpu_video

                    resident = gpu_video.available() and pipe.device == "cuda" and hasattr(pipe, "process_gpu")
                except Exception:
                    resident = False
            ok = self._run_resident(pipe, info) if resident else self._run_pipes(pipe, info)
            self.wall_s = time.perf_counter() - t0
            if self._cancel.is_set():
                self._remove_partial()
                self.state, self.message = "cancelled", "Export cancelled."
            elif ok:
                self.state, self.message = "done", f"Saved {os.path.basename(self.out)}"
            else:
                self._remove_partial()
                self.state, self.message = "error", "FFmpeg could not write the output file."
        except FileNotFoundError:
            self.state, self.message = "error", "FFmpeg was not found. Install FFmpeg and put it on PATH."
        except Exception as e:  # shown calmly in the UI, details for the developer
            self.state = "error"
            self.message = f"Export stopped: {e.__class__.__name__}: {e}"
            self.details = traceback.format_exc()

    def _remove_partial(self) -> None:
        try:
            if os.path.exists(self.out):
                os.remove(self.out)
        except OSError:
            pass

    def _run_resident(self, pipe, info) -> bool:
        from ..cli import side_by_side_gpu
        from ..gpu_video import GpuVideoReader, GpuVideoWriter

        fps = info.fps
        start_frame = round((self.start_s or 0) * float(fps))
        max_frames = round(self.duration_s * float(fps)) if self.duration_s else None
        reader = GpuVideoReader(self.src, start_frame=start_frame, max_frames=max_frames)
        a_start = start_frame / float(fps) if start_frame else None
        writer = GpuVideoWriter(self.out, reader.width, reader.height, fps, audio_from=self.src, audio_start=a_start)
        self.path_used = "GPU-resident (NVDEC, CUDA, NVENC)"
        try:
            for frame in reader:
                if self._cancel.is_set():
                    break
                r = pipe.process_gpu(frame)
                self.proc_ms.append(r.timings_ms.get("total", 0.0))
                writer.write(side_by_side_gpu(frame, r.output) if self.sbs else r.output)
                self.done_frames += 1
        finally:
            reader.close()
            rc = writer.close()
        return rc == 0

    def _run_pipes(self, pipe, info) -> bool:
        from .. import gpu
        from ..cli import side_by_side
        from ..video import VideoReader, VideoWriter

        cuda = gpu.available()
        reader = VideoReader(self.src, hwaccel=cuda, start=self.start_s, duration=self.duration_s)
        writer = VideoWriter(self.out, reader.width, reader.height, info.fps, audio_from=self.src, nvenc=cuda,
                             audio_start=self.start_s, audio_duration=self.duration_s)
        self.path_used = "FFmpeg pipes" + (" (NVDEC/NVENC)" if cuda else " (CPU)")
        try:
            for frame in reader:
                if self._cancel.is_set():
                    break
                r = pipe.process(frame)
                self.proc_ms.append(r.timings_ms.get("total", 0.0))
                writer.write(side_by_side(frame, r.output) if self.sbs else r.output)
                self.done_frames += 1
        finally:
            reader.close()
            rc = writer.close()
        return rc == 0
