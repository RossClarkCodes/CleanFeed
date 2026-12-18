"""Video I/O through FFmpeg subprocesses (NVDEC decode / NVENC encode when available).

Frames cross the process boundary as raw BGR24. Audio is never decoded: the writer copies the
source's audio stream into the output, and because CleanFeed emits exactly one output frame per
input frame at the source frame rate, audio stays in sync (constant-frame-rate sources).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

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
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    fps = Fraction(v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1")
    if fps == 0:
        fps = Fraction(v.get("r_frame_rate", "30/1"))
    n = v.get("nb_frames")
    return VideoInfo(int(v["width"]), int(v["height"]), fps, int(n) if n and n.isdigit() else None,
                     has_audio, v.get("codec_name", "?"))


class VideoReader:
    def __init__(self, path: str, hwaccel: bool = True, size: tuple[int, int] | None = None,
                 start: float | None = None, duration: float | None = None):
        self.info = probe(path)
        self.width, self.height = size or (self.info.width, self.info.height)
        cmd = [FFMPEG, "-v", "error", "-nostdin"]
        if hwaccel:
            cmd += ["-hwaccel", "cuda"]
        if start:
            cmd += ["-ss", str(start)]
        cmd += ["-i", path]
        if duration:
            cmd += ["-t", str(duration)]
        vf = [f"scale={self.width}:{self.height}:flags=bicubic"] if size else []
        if vf:
            cmd += ["-vf", ",".join(vf)]
        cmd += ["-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=self.width * self.height * 3 * 2)
        self.frame_bytes = self.width * self.height * 3

    def __iter__(self) -> Iterator[np.ndarray]:
        assert self.proc.stdout is not None
        while True:
            buf = self.proc.stdout.read(self.frame_bytes)
            if len(buf) < self.frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)
        self.close()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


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
            cmd += ["-i", audio_from, "-map", "0:v", "-map", "1:a?", "-c:a", "copy", "-shortest"]
        if nvenc:
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(quality), "-b:v", "0"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(quality)]
        cmd += ["-pix_fmt", "yuv420p", path]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        return self.proc.wait()
