"""Pure scheduling and statistics logic (no Qt, no threads) so it can be unit-tested directly.

Presentation rule: a frame is shown once its timestamp is <= the master (audio) clock. When several
frames are due at once, only the newest is shown and the older ones are dropped (counted), so video
never drifts behind audio. A due frame that is later than ``max_late`` is dropped too.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Frame:
    """One decoded (and possibly processed) frame travelling from the workers to the display."""

    index: int                       # frame number in the source
    pts: float                       # presentation time, seconds
    data: Any = None                 # decoded frame: BGR numpy (FFmpeg path) or RGB CUDA tensor (GPU path)
    result: Any = None               # cleanfeed.api.FrameResult, or None when processing was not run
    image: np.ndarray | None = None  # host image ready to paint (what the display shows)
    fmt: str = "BGR"                 # channel order of ``image``
    content: str = ""                # which View the image holds ("Processed", "Original", "Side by side")
    t_decoded: float = 0.0           # perf_counter when decode finished
    t_processed: float = 0.0         # perf_counter when processing finished
    t_ready: float = 0.0             # perf_counter when the host image was ready
    generation: int = 0              # bumps on every seek; stale frames are discarded
    meta: dict = field(default_factory=dict)


class FrameScheduler:
    def __init__(self, frame_duration: float, max_late: float | None = None):
        self.frame_duration = frame_duration
        self.max_late = 3.0 * frame_duration if max_late is None else max_late
        self.queue: deque[Frame] = deque()
        self.dropped = 0

    def push(self, frame: Frame) -> None:
        self.queue.append(frame)

    def clear(self) -> None:
        self.queue.clear()

    def __len__(self) -> int:
        return len(self.queue)

    def next_due_in(self, clock: float) -> float | None:
        """Seconds until the head frame becomes due (negative if overdue), None if empty."""
        return self.queue[0].pts - clock if self.queue else None

    def pick(self, clock: float) -> tuple[Frame | None, list[Frame]]:
        """Return (frame to present now or None, frames dropped by this call)."""
        due: list[Frame] = []
        while self.queue and self.queue[0].pts <= clock + 1e-6:
            due.append(self.queue.popleft())
        if not due:
            return None, []
        show, dropped = due[-1], due[:-1]
        if clock - show.pts > self.max_late:
            dropped.append(show)
            show = None
        self.dropped += len(dropped)
        return show, dropped


def should_skip_processing(pts: float, clock: float, est_proc_s: float, max_late: float, playing: bool) -> bool:
    """Skip the pipeline for a frame that would be dropped at display time anyway (saves the GPU)."""
    return playing and clock + est_proc_s > pts + max_late


class RollingWindow:
    """(time, value) samples kept for ``seconds``; used for p50s and rates over the last 2 s."""

    def __init__(self, seconds: float = 2.0):
        self.seconds = seconds
        self.samples: deque[tuple[float, float]] = deque()

    def add(self, t: float, value: float = 0.0) -> None:
        self.samples.append((t, value))
        self._trim(t)

    def _trim(self, now: float) -> None:
        while self.samples and self.samples[0][0] < now - self.seconds:
            self.samples.popleft()

    def clear(self) -> None:
        self.samples.clear()

    def values(self, now: float) -> list[float]:
        self._trim(now)
        return [v for _, v in self.samples]

    def percentile(self, now: float, q: float) -> float | None:
        v = self.values(now)
        return float(np.percentile(v, q)) if v else None

    def rate(self, now: float) -> float:
        """Events per second over the window (0 until two samples exist)."""
        self._trim(now)
        if len(self.samples) < 2:
            return 0.0
        span = max(self.samples[-1][0] - self.samples[0][0], 1e-6)
        return (len(self.samples) - 1) / span

    def total(self, now: float) -> float:
        return float(sum(self.values(now)))
