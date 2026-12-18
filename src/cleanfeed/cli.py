"""Command line: process a recorded video.

    cleanfeed process INPUT -o OUTPUT [--side-by-side SBS.mp4] [--start S] [--duration D]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import cv2
import numpy as np

from .pipeline import build_default
from .video import VideoReader, VideoWriter


def side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    half = (w // 2) & ~1, (h // 2) & ~1
    sa = cv2.resize(a, half, interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, half, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), np.uint8)
    y = (h - half[1]) // 2
    canvas[y:y + half[1], :half[0]] = sa
    canvas[y:y + half[1], w - half[0]:] = sb
    for text, x in (("ORIGINAL", 16), ("CLEANFEED", w - half[0] + 16)):
        cv2.putText(canvas, text, (x, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def cmd_process(args: argparse.Namespace) -> int:
    reader = VideoReader(args.input, hwaccel=not args.no_hwaccel, start=args.start, duration=args.duration)
    w, h, fps = reader.width, reader.height, reader.info.fps
    out = VideoWriter(args.output, w, h, fps, audio_from=args.input, nvenc=not args.no_nvenc,
                      audio_start=args.start, audio_duration=args.duration)
    sbs = (VideoWriter(args.side_by_side, w, h, fps, audio_from=args.input, nvenc=not args.no_nvenc,
                       audio_start=args.start, audio_duration=args.duration) if args.side_by_side else None)
    pipe = build_default()
    times, n, edited = [], 0, 0
    t_wall = time.perf_counter()
    for frame in reader:
        r = pipe.process(frame)
        times.append(r.timings_ms.get("total", 0.0))
        edited += r.edited
        out.write(r.output)
        if sbs:
            sbs.write(side_by_side(frame, r.output))
        n += 1
        if n % 120 == 0:
            print(f"  {n} frames, median {np.median(times):.1f} ms/frame (processing only)", flush=True)
    rc = out.close()
    if sbs:
        rc |= sbs.close()
    wall = time.perf_counter() - t_wall
    ts = np.array(times) if times else np.zeros(1)
    summary = {
        "frames": n, "edited_frames": edited, "wall_s": round(wall, 2), "wall_fps": round(n / max(wall, 1e-9), 2),
        "proc_ms_mean": round(float(ts.mean()), 2), "proc_ms_p50": round(float(np.median(ts)), 2),
        "proc_ms_p95": round(float(np.percentile(ts, 95)), 2), "proc_ms_max": round(float(ts.max()), 2),
        "pipeline": pipe.name, "device": "cpu-numpy",
    }
    print(json.dumps(summary, indent=2))
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cleanfeed", description="All the game. None of the noise.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process", help="process a recorded video file")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--side-by-side")
    p.add_argument("--start", type=float)
    p.add_argument("--duration", type=float)
    p.add_argument("--no-hwaccel", action="store_true")
    p.add_argument("--no-nvenc", action="store_true")
    p.set_defaults(func=cmd_process)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
