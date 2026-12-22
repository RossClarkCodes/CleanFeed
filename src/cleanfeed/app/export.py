"""Export: run the engine over a whole file in a background thread, audio copied from the source.

Same engine and I/O as ``cleanfeed process``: GPU-resident NVDEC -> process_gpu -> NVENC when
available, else FFmpeg pipes with ``pipeline.process``. Progress and cancel are thread-safe.
"""

from __future__ import annotations

import os
import threading
import time
import traceback

from .modes import Quality, build_pipeline, ice_for_source


class ExportJob:
    def __init__(self, src: str, out: str, side_by_side: bool = False, mode: Quality = Quality.QUALITY,
                 start: float | None = None, duration: float | None = None, resident: bool | None = None,
                 device: str = "auto", auto_ice: bool = False, ice_samples: tuple | None = None):
        self.src, self.out, self.sbs, self.mode = src, out, side_by_side, mode
        self.start_s, self.duration_s = start, duration
        self.resident = resident
        self.device = device
        self.auto_ice = auto_ice
        self.ice_samples = ice_samples
        self.state = "idle"          # idle | running | done | cancelled | error
        self.message = ""
        self.details = ""
        self.done_frames = 0
        self.total_frames: int | None = None
        self.proc_ms: list[float] = []
        self.wall_s = 0.0
        self.path_used = ""
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def progress(self) -> float:
        if self.state == "done":
            return 1.0
        if not self.total_frames:
            return 0.0
        return min(0.999, self.done_frames / self.total_frames)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("This export job has already started.")
        self.state = "running"
        self._thread = threading.Thread(target=self._run, daemon=False, name="cleanfeed-export")
        self._thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        t0 = time.perf_counter()
        try:
            from ..video import check_paths, frame_range, probe

            if self._cancel.is_set():
                self.state, self.message = "cancelled", "Export cancelled."
                return
            check_paths(self.src, [self.out])
            info = probe(self.src)
            if self.start_s is not None or self.duration_s is not None:
                _, self.total_frames = frame_range(info, self.start_s, self.duration_s)
            else:
                # Count directly from the probe when possible. FileSource can also
                # estimate progress from container duration if nb_frames is absent.
                self.total_frames = getattr(info, "frames", None)
                if self.total_frames is None:
                    from .sources import FileSource

                    self.total_frames = FileSource(self.src).frames
            pipe = build_pipeline(self.mode, self.device, debug_masks=False)
            if self.ice_samples is None:
                pipe.ice = ice_for_source(self.src, self.auto_ice)
            else:
                from ..ice import IceCleaner

                # An explicit empty selection also overrides a registered profile.
                pipe.ice = IceCleaner(self.ice_samples) if self.ice_samples else None
            resident = self.resident
            if resident is None:
                try:
                    from .. import gpu_video

                    resident = gpu_video.available() and pipe.device == "cuda" and hasattr(pipe, "process_gpu")
                except Exception:
                    resident = False
            ok = self._run_resident(pipe, info) if resident else self._run_pipes(pipe, info)
            if ok:
                self.message = f"Saved {os.path.basename(self.out)}"
                self.state = "done"
            elif self._cancel.is_set():
                self.message = "Export cancelled."
                self.state = "cancelled"
            else:
                self.message = "FFmpeg could not write the output file."
                self.state = "error"
        except Exception as e:  # shown calmly in the UI, details for the developer
            self.details = traceback.format_exc()
            if isinstance(e, FileNotFoundError) and not os.path.exists(self.src):
                self.message = "The source recording could not be found."
            elif isinstance(e, FileNotFoundError):
                self.message = "Check the destination folder and FFmpeg installation."
            elif isinstance(e, PermissionError):
                self.message = "Close the destination video and choose a writable folder."
            elif isinstance(e, BrokenPipeError):
                self.message = "The encoder stopped. Check disk space and the video format."
            else:
                self.message = f"Export stopped. {e}"
            self.state = "error"
        finally:
            self.wall_s = time.perf_counter() - t0

    def _record_progress(self, elapsed: float) -> None:
        self.proc_ms.append(elapsed)
        self.done_frames += 1

    def _encode(self, pipe, info, resident: bool) -> bool:
        from .. import gpu
        from ..cli import export_stream

        cuda = self.device != "cpu" and gpu.available()
        self.path_used = "GPU-resident (NVDEC, CUDA, NVENC)" if resident else (
            "FFmpeg pipes" + (" (NVDEC/NVENC)" if cuda else " (CPU)")
        )
        n, _ = export_stream(pipe, self.src, [(self.out, self.sbs)], info, resident=resident, hwaccel=cuda,
                             nvenc=cuda, start=self.start_s, duration=self.duration_s,
                             progress=self._record_progress, cancelled=self._cancel.is_set)
        return n > 0

    def _run_resident(self, pipe, info) -> bool:
        return self._encode(pipe, info, resident=True)

    def _run_pipes(self, pipe, info) -> bool:
        return self._encode(pipe, info, resident=False)
