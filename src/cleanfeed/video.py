"""Video I/O through FFmpeg subprocesses (NVDEC decode / NVENC encode when available).

Frames cross the process boundary as raw BGR24. Audio is never decoded: the writer copies the
source's audio stream into the output, and because CleanFeed emits exactly one output frame per
input frame at the source frame rate, audio stays in sync (constant-frame-rate sources).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    frames: int | None
    has_audio: bool
    codec: str


def probe(path: str) -> VideoInfo:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, encoding="utf-8", errors="replace", check=True, creationflags=_NO_WINDOW,
    ).stdout
    info = json.loads(out)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        raise ValueError("No video track was found.")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    for name in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = Fraction(v.get(name) or "0")
        except (ValueError, ZeroDivisionError):
            continue
        if fps > 0:
            break
    else:
        raise ValueError("The video has no usable frame rate.")
    n = v.get("nb_frames")
    return VideoInfo(int(v["width"]), int(v["height"]), fps, int(n) if n and n.isdigit() else None,
                     has_audio, v.get("codec_name", "?"))


def frame_range(info: VideoInfo, start: float | None, duration: float | None) -> tuple[int, int | None]:
    """Quantize once for the decoder, audio trim, encoder and progress display."""
    rate = float(info.fps)
    if start is not None and (not math.isfinite(start) or start < 0):
        raise ValueError("Choose a nonnegative start time.")
    if duration is not None and (not math.isfinite(duration) or round(duration * rate) <= 0):
        raise ValueError("Choose a duration of at least one frame.")
    first = round((start or 0) * rate)
    count = round(duration * rate) if duration is not None else None
    if info.frames is not None:
        left = info.frames - first
        if left <= 0:
            raise ValueError("The start time is beyond the last video frame.")
        count = min(left, count) if count is not None else left
    return first, count


def check_paths(source: str, destinations: list[str]) -> None:
    """Reject path aliases, including hard links, before starting any encoder."""
    seen = [Path(source).resolve()]
    for dest in destinations:
        path = Path(dest).resolve()
        if path in seen or (path.exists() and any(p.exists() and path.samefile(p) for p in seen)):
            raise ValueError("Choose different file names for the source and each export.")
        if not path.parent.is_dir():
            raise ValueError("The export folder does not exist.")
        if path.is_dir():
            raise ValueError("Choose a video file name in the export folder.")
        seen.append(path)


@contextmanager
def staged_output(destination: str) -> Iterator[str]:
    """Never open the requested path for writing. Replace it only after validation."""
    dest = Path(destination)
    fd, name = tempfile.mkstemp(prefix=".cleanfeed-", suffix=dest.suffix, dir=dest.parent)
    os.close(fd)
    try:
        yield name
    finally:
        Path(name).unlink(missing_ok=True)


def verify_output(path: str, info: VideoInfo, frames: int) -> None:
    result = probe(path)
    if not frames or (result.frames is not None and result.frames != frames):
        raise RuntimeError("The encoder did not save all video frames.")
    if (result.width, result.height) != (info.width, info.height):
        raise RuntimeError("The exported video has the wrong dimensions.")
    if info.has_audio and not result.has_audio:
        raise RuntimeError("The export is missing the source audio.")


class VideoReader:
    def __init__(self, path: str, hwaccel: bool = True, size: tuple[int, int] | None = None,
                 start: float | None = None, duration: float | None = None, frame_limit: int | None = None):
        self.info = probe(path)
        self.width, self.height = size or (self.info.width, self.info.height)
        cmd = [FFMPEG, "-v", "error", "-nostdin"]
        if hwaccel:
            cmd += ["-hwaccel", "cuda"]
        if start:
            cmd += ["-ss", str(start)]
        cmd += ["-i", path]
        if frame_limit is not None:
            cmd += ["-frames:v", str(frame_limit)]
        elif duration:
            cmd += ["-t", str(duration)]
        vf = [f"scale={self.width}:{self.height}:flags=bicubic"] if size else []
        if vf:
            cmd += ["-vf", ",".join(vf)]
        cmd += ["-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.cmd = cmd
        self._stopped = False
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=self.width * self.height * 3 * 2,
                                     creationflags=_NO_WINDOW)
        self.frame_bytes = self.width * self.height * 3

    def __iter__(self) -> Iterator[np.ndarray]:
        assert self.proc.stdout is not None
        while not self._stopped:
            try:
                buf = self.proc.stdout.read(self.frame_bytes)
            except ValueError:
                if self._stopped:  # A simultaneous seek closed this reader.
                    return
                raise
            if len(buf) < self.frame_bytes:
                # A failed decoder also closes stdout. Never publish an incomplete game.
                code = self.proc.wait()
                if not self._stopped and (buf or code != 0):
                    raise RuntimeError("The video decoder stopped before the recording ended.")
                return
            yield np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)

    def close(self) -> None:
        self._stopped = True
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        if self.proc.stdout:
            self.proc.stdout.close()


class VideoWriter:
    def __init__(self, path: str, width: int, height: int, fps: Fraction, audio_from: str | None = None,
                 nvenc: bool = True, quality: int = 19, audio_start: float | None = None,
                 audio_duration: float | None = None):
        self.width, self.height = width, height
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        if audio_from:
            if audio_start:
                cmd += ["-ss", str(audio_start)]
            if audio_duration:
                cmd += ["-t", str(audio_duration)]
            # Audio can end early. -shortest would cut off the final video frames.
            cmd += ["-i", audio_from, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        if nvenc:
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(quality), "-b:v", "0"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(quality)]
        cmd += ["-pix_fmt", "yuv420p", path]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, creationflags=_NO_WINDOW)

    def write(self, frame: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def abort(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        if self.proc.stdin:
            with suppress(BrokenPipeError):
                self.proc.stdin.close()
        self.proc.wait()

    def close(self) -> int:
        if self.proc.stdin:
            with suppress(BrokenPipeError):
                self.proc.stdin.close()
        return self.proc.wait()
