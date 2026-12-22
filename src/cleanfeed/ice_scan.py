"""Preview tracker-ready ice references without writing a profile or changing playback."""

from __future__ import annotations

import subprocess
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from .auto_ice import _propose, _similar
from .geometry import detect_board
from .ice import WIDTH, IceCleaner
from .video import FFMPEG, probe


def _keyframes(path, stop):
    # Match the tracker scale. Skip dependent pictures instead of decoding an entire game.
    info = probe(str(path))
    height = round(info.height * WIDTH / info.width)
    if not 180 <= height <= 960:
        raise ValueError("Unsupported rink camera aspect ratio.")
    cmd = [
        FFMPEG, "-nostdin", "-v", "error", "-skip_frame", "nokey", "-threads", "2",
        "-i", str(path), "-map", "0:v:0", "-filter_threads", "1", "-vf",
        f"scale={WIDTH}:{height}:flags=area", "-frames:v", "480", "-fps_mode", "passthrough",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            while not stop.is_set():
                data = proc.stdout.read(WIDTH * height * 3)
                if not data:
                    if proc.wait():
                        raise ValueError("Could not scan this video. Try a local MP4 recording.")
                    return
                if len(data) != WIDTH * height * 3:
                    raise ValueError("The video ended during a frame.")
                yield np.frombuffer(data, np.uint8).reshape(height, WIDTH, 3)
        finally:
            if proc.poll() is None:
                proc.kill()


def _samples(frame, board):
    # Some feeds expose the ice below the discovery threshold. Use gain only
    # for proposing boxes. Always check and track the original pixel values.
    dim = np.mean(frame[len(frame) * 3 // 8::5, ::5, 1] > 195) < .15
    working = cv2.convertScaleAbs(frame, alpha=1.22) if dim else frame
    for sample in _propose(working, board, WIDTH):
        x, y, w, h = sample.x, sample.y, sample.w, sample.h
        if dim:
            sample.tile = frame[y:y+h, x:x+w].copy()
        try:
            tracker = IceCleaner([sample.tile])
        except ValueError:
            continue
        for (x0, y0, x1, y1), *_ in tracker.update(frame, board, WIDTH):
            if x0 < x + w / 2 < x1 and y0 < y + h / 2 < y1:
                yield sample
                break


def scan_ice(path: str, stop: Event) -> tuple[np.ndarray, ...]:
    """Suggest isolated prints for human review. Never silently enable them."""
    if stop.is_set():
        return ()
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Choose a local recording.")
    groups = []
    frames = _keyframes(source, stop)
    try:
        for frame in frames:
            if stop.is_set():
                return ()
            board = detect_board(frame, small=frame)
            if board is None or board.confidence < .57:
                continue
            for sample in _samples(frame, board):
                for group in groups:
                    if _similar(sample, group[0], .58):
                        group[1] += 1
                        if sample.quality > group[0].quality:
                            group[0] = sample
                        break
                else:
                    if len(groups) < 80:
                        groups.append([sample, 1])
    finally:
        frames.close()
    groups.sort(key=lambda g: (g[1], g[0].quality), reverse=True)
    return tuple(sample.tile for sample, hits in groups[:24] if hits > 1 or sample.quality >= 35)
