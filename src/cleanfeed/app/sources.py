"""Input sources. Playback talks to a ``Source``; a recorded file is the only one wired today.

A live source (capture card, camera, window capture) would implement the same small interface with
``seekable = False``, ``duration = None`` and a wall clock instead of the file's audio track.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..video import FFMPEG, FFPROBE, VideoReader, probe

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class SourceError(Exception):
    """A calm, user-facing explanation of why a source cannot be opened."""


class FileSource:
    kind = "file"
    seekable = True

    def __init__(self, path: str):
        if not os.path.isfile(path):
            raise SourceError(f"The file could not be found:\n{path}")
        self.path = path
        self.label = os.path.basename(path)
        try:
            info = probe(path)
        except FileNotFoundError as e:
            raise SourceError("FFmpeg was not found. Install FFmpeg and make sure ffmpeg and ffprobe are on PATH.") from e
        except (subprocess.CalledProcessError, StopIteration, KeyError, ValueError, ZeroDivisionError) as e:
            raise SourceError(f"This file does not look like a video CleanFeed can read:\n{self.label}") from e
        self.width, self.height = info.width, info.height
        self.fps: Fraction = info.fps if info.fps > 0 else Fraction(30)
        self.has_audio = info.has_audio
        self.codec = info.codec
        self.duration = _duration(path) or (info.frames / float(self.fps) if info.frames else None)
        self.frames = info.frames or (round(self.duration * float(self.fps)) if self.duration else None)

    @property
    def frame_duration(self) -> float:
        return 1.0 / float(self.fps)

    def open(self, start: float = 0.0) -> FileReader:
        from .. import gpu  # imports torch: keep it off the GUI start-up path

        return FileReader(self.path, start, hwaccel=gpu.available())


class FileReader:
    """Iterator of (index, pts, frame) from ``start``; ``close()`` may be called from another thread."""

    def __init__(self, path: str, start: float, hwaccel: bool):
        self.reader = VideoReader(path, hwaccel=hwaccel, start=start if start > 0 else None)
        self.start = start
        self.fps = float(self.reader.info.fps) or 30.0
        self.first_index = round(start * self.fps)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        for i, frame in enumerate(self.reader):
            idx = self.first_index + i
            yield idx, idx / self.fps, frame

    def close(self) -> None:
        self.reader.close()


def _duration(path: str) -> float | None:
    try:
        out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of",
                              "default=nw=1:nk=1", path], capture_output=True, text=True, timeout=20,
                             creationflags=_NO_WINDOW).stdout.strip()
        return float(out) if out and out != "N/A" else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@dataclass
class SourceOption:
    label: str
    kind: str              # "file" | "camera" | "window"
    available: bool
    note: str = ""


def list_capture_devices(timeout: float = 6.0) -> list[str]:
    """Video capture device names (DirectShow) as FFmpeg sees them. Never opens a device."""
    if sys.platform != "win32":
        return []
    try:
        err = subprocess.run([FFMPEG, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                             capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW).stderr
    except (OSError, subprocess.SubprocessError):
        return []
    names = []
    for line in err.splitlines():
        m = re.search(r'"([^"]+)"\s*\(video\)', line)
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return names


def source_options(capture_devices: list[str]) -> list[SourceOption]:
    opts = [SourceOption("Video file", "file", True)]
    opts += [SourceOption(f"Camera / capture: {n}", "camera", False, "coming soon") for n in capture_devices]
    opts.append(SourceOption("Window capture", "window", False, "coming soon"))
    return opts
