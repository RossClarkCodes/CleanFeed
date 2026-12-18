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


def side_by_side_gpu(a, b):
    """Torch RGB CUDA version of side_by_side (labels drawn on a small CPU strip, uploaded once)."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    h, w = a.shape[:2]
    hw, hh = (w // 2) & ~1, (h // 2) & ~1
    def half(x):
        y = F.interpolate(x.permute(2, 0, 1)[None].float(), size=(hh, hw), mode="area")
        return (y[0].permute(1, 2, 0) + 0.5).clamp(0, 255).to(torch.uint8)
    canvas = torch.zeros((h, w, 3), dtype=torch.uint8, device=a.device)
    y = (h - hh) // 2
    canvas[y:y + hh, :hw] = half(a)
    canvas[y:y + hh, w - hw:] = half(b)
    label = np.zeros((40, w, 3), np.uint8)
    for text, x in (("ORIGINAL", 16), ("CLEANFEED", w - hw + 16)):
        cv2.putText(label, text, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if y >= 46:
        canvas[y - 46:y - 6] = torch.as_tensor(label, device=a.device)
    return canvas


def _process_gpu_resident(args: argparse.Namespace) -> int:
    from .gpu_video import GpuVideoReader, GpuVideoWriter
    from .video import probe

    info = probe(args.input)
    start_frame = int(round((args.start or 0) * float(info.fps)))
    max_frames = int(round(args.duration * float(info.fps))) if args.duration else None
    reader = GpuVideoReader(args.input, start_frame=start_frame, max_frames=max_frames)
    w, h, fps = reader.width, reader.height, info.fps
    a_start = start_frame / float(fps) if start_frame else None
    out = GpuVideoWriter(args.output, w, h, fps, audio_from=args.input, audio_start=a_start)
    sbs = GpuVideoWriter(args.side_by_side, w, h, fps, audio_from=args.input, audio_start=a_start) \
        if args.side_by_side else None
    pipe = build_default(device="cuda", debug_masks=False)
    times, n, edited = [], 0, 0
    t_wall = time.perf_counter()
    for frame in reader:
        r = pipe.process_gpu(frame)
        times.append(r.timings_ms.get("total", 0.0))
        edited += r.edited
        out.write(r.output)
        if sbs:
            sbs.write(side_by_side_gpu(frame, r.output))
        n += 1
        if n % 600 == 0:
            print(f"  {n} frames, median {np.median(times):.1f} ms/frame (processing only)", flush=True)
    wall = time.perf_counter() - t_wall
    rc = out.close()
    if sbs:
        rc |= sbs.close()
    _print_summary(n, edited, wall, times, pipe.name + "-resident", "cuda (NVDEC/NVENC, GPU-resident)")
    return rc


def _print_summary(n, edited, wall, times, name, device) -> None:
    ts = np.array(times) if times else np.zeros(1)
    summary = {
        "frames": n, "edited_frames": int(edited), "wall_s": round(wall, 2), "wall_fps": round(n / max(wall, 1e-9), 2),
        "proc_ms_mean": round(float(ts.mean()), 2), "proc_ms_p50": round(float(np.median(ts)), 2),
        "proc_ms_p95": round(float(np.percentile(ts, 95)), 2), "proc_ms_max": round(float(ts.max()), 2),
        "pipeline": name, "device": device,
    }
    print(json.dumps(summary, indent=2))


def cmd_process(args: argparse.Namespace) -> int:
    if not args.no_hwaccel and not args.no_nvenc:
        from . import gpu_video
        if gpu_video.available():
            return _process_gpu_resident(args)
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
    _print_summary(n, edited, wall, times, pipe.name, pipe.device + " (FFmpeg pipes)")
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
