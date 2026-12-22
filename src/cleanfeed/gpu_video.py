"""GPU-resident video I/O with PyNvVideoCodec (MIT): NVDEC -> CUDA tensor -> NVENC.

Frames never touch host memory. The writer produces an H.264 elementary stream on NVENC, then
remuxes it (stream copy, no re-encode) with the source's audio into MP4 at the source frame rate,
one output frame per input frame, so audio stays in sync for constant-frame-rate sources.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections import deque
from collections.abc import Iterator
from fractions import Fraction

import torch

from .video import FFMPEG, probe

try:
    import PyNvVideoCodec as nvc
except Exception:  # pragma: no cover
    nvc = None


def available() -> bool:
    return nvc is not None and torch.cuda.is_available()


class GpuVideoReader:
    """Yields RGB uint8 (H, W, 3) CUDA tensors. Each yielded tensor is our own copy (decoder
    surfaces are recycled), so it may be held across iterations."""

    def __init__(self, path: str, start_frame: int = 0, max_frames: int | None = None, buffer: int = 8):
        self.info = probe(path)
        self.width, self.height = self.info.width, self.info.height
        self.max_frames = max_frames
        self.dec = nvc.ThreadedDecoder(path, buffer_size=buffer, use_device_memory=True,
                                       output_color_type=nvc.OutputColorType.RGB, start_frame=start_frame)

    def __iter__(self) -> Iterator[torch.Tensor]:
        n = 0
        while self.max_frames is None or n < self.max_frames:
            batch = self.dec.get_batch_frames(1)
            if not batch:
                break
            yield torch.from_dlpack(batch[0]).clone()
            n += 1

    def close(self) -> None:
        try:
            self.dec.end()
        except Exception:
            pass


class GpuVideoWriter:
    def __init__(self, path: str, width: int, height: int, fps: Fraction, audio_from: str | None = None,
                 audio_start: float | None = None, audio_duration: float | None = None, cq: int = 19):
        self.path, self.fps, self.audio_from = path, fps, audio_from
        self.audio_start, self.audio_duration = audio_start, audio_duration
        self.enc = nvc.CreateEncoder(width, height, "ABGR", False, codec="h264", preset="P4",
                                     tuning_info="low_latency", rc="vbr", cq=cq, fps=round(float(fps)),
                                     gop=int(round(float(fps))) * 2, bf=0)
        # A burst at a cut or end of input can fill the encoder queue.
        # Keep submitted surfaces alive until their packet comes back.
        # Without B frames submission and packet order are identical.
        self._free = deque()
        self._submitted = deque()
        fd, self.es_path = tempfile.mkstemp(suffix=".h264", dir=os.path.dirname(os.path.abspath(path)) or ".")
        self.es = os.fdopen(fd, "wb")
        self.frames = 0

    def write(self, rgb: torch.Tensor) -> None:
        if self._free:
            rgba = self._free.popleft()
        else:
            rgba = rgb.new_empty((*rgb.shape[:2], 4))
            rgba[..., 3] = 255
        rgba[..., :3] = rgb       # ABGR surface = R,G,B,A bytes in memory
        # PyTorch's fence orders the copy before Encode. It cannot stop
        # the next frame overwriting a surface still in use by NVENC.
        torch.cuda.current_stream(rgba.device).synchronize()
        self._submitted.append(rgba)
        for pkt in self.enc.Encode(rgba):
            self.es.write(bytes(pkt["data"]))
            self._free.append(self._submitted.popleft())
        self.frames += 1

    def abort(self) -> None:
        """Discard the owned elementary stream, even on failed encoding or muxing."""
        if self.es_path is not None:
            try:
                self.es.close()
            finally:
                try:
                    os.remove(self.es_path)
                except FileNotFoundError:
                    pass
                self.es_path = None

    def close(self) -> int:
        try:
            return self._mux()
        finally:
            self.abort()

    def _mux(self) -> int:
        for pkt in self.enc.EndEncode():
            self.es.write(bytes(pkt["data"]))
        self.es.close()
        # Raw H.264 has no timestamps: generate them at the source rate and cut audio to the exact
        # video duration (-shortest is unreliable without input timestamps and drops the audio).
        duration = self.frames / float(self.fps)
        cmd = [FFMPEG, "-v", "error", "-y", "-fflags", "+genpts", "-framerate", str(self.fps), "-i", self.es_path]
        if self.audio_from:
            if self.audio_start:
                cmd += ["-ss", str(self.audio_start)]
            cmd += ["-i", self.audio_from, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        # NVENC embeds an integer fps in the raw bitstream. FFmpeg otherwise
        # prefers that over -framerate, losing 3.6 seconds/hour on 59.94 fps
        # video. There are no B-frames, so packet N is also display frame N.
        step = f"{self.fps.denominator}/{self.fps.numerator}/TB"
        timestamps = f"setts=pts=round(N*{step}):dts=round(N*{step}):duration=round({step})"
        cmd += ["-c:v", "copy", "-bsf:v", timestamps, "-video_track_timescale", str(self.fps.numerator),
                "-t", f"{duration:.6f}", "-movflags", "+faststart", self.path]
        return subprocess.call(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
