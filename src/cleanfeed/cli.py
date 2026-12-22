"""Command line: process a recorded video.

    cleanfeed process INPUT -o OUTPUT [--side-by-side SBS.mp4] [--start S] [--duration D]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack

import cv2
import numpy as np

from .continuity import composite, transitions
from .pipeline import build_default
from .profiles import load_registered
from .video import VideoInfo, VideoReader, VideoWriter, check_paths, frame_range, probe, staged_output, verify_output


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


def _build_pipeline(args: argparse.Namespace, **kwargs):
    pipe = build_default(ice_profile=args.ice_profile, **kwargs)
    if not args.ice_profile and not getattr(args, "no_ice", False):
        pipe.ice = load_registered(args.input)
        if pipe.ice is None and getattr(args, "auto_ice", False):
            from .auto_ice import AutoIce

            pipe.ice = AutoIce()
    return pipe


def export_stream(pipe, source: str, outputs: list[tuple[str, bool]], info: VideoInfo, *,
                  resident: bool, hwaccel: bool, nvenc: bool, start: float | None, duration: float | None,
                  progress: Callable[[float], None], cancelled: Callable[[], bool]) -> tuple[int, int]:
    """One transactional export path for the desktop and CLI.

    Each output specifies its path and whether to compose the comparison view.
    All encoders finish and pass validation before replacing any destination.
    """
    check_paths(source, [dest for dest, _ in outputs])
    first, count = frame_range(info, start, duration)
    offset = first / float(info.fps) if first else None
    length = count / float(info.fps) if count else None
    with ExitStack() as stack:
        staged = [stack.enter_context(staged_output(dest)) for dest, _ in outputs]
        if resident:
            from .gpu_video import GpuVideoReader, GpuVideoWriter

            reader = GpuVideoReader(source, start_frame=first, max_frames=count)
            writer_cls, options = GpuVideoWriter, {}
            compose = side_by_side_gpu
        else:
            reader = VideoReader(source, hwaccel=hwaccel, start=offset, frame_limit=count)
            writer_cls, options = VideoWriter, {"nvenc": nvenc}
            compose = side_by_side
        stack.callback(reader.close)
        writers = []
        for path in staged:
            writer = writer_cls(path, reader.width, reader.height, info.fps, audio_from=source,
                                audio_start=offset, audio_duration=length, **options)
            stack.callback(writer.abort)
            writers.append(writer)
        stream = pipe.process_gpu_stream(reader, confirm_start=True) if resident else pipe.process_stream(reader)
        if hasattr(stream, "close"):
            stack.callback(stream.close)
        n = edited = 0
        for frame, result, opacity in transitions(stream, info.fps):
            if cancelled():
                return 0, 0
            image = composite(frame, result.output, opacity)
            for writer, (_, compare) in zip(writers, outputs, strict=True):
                writer.write(compose(frame, image) if compare else image)
            n += 1
            edited += int(opacity > 0)
            progress(result.timings_ms.get("total", 0.0))
        if cancelled():
            return 0, 0
        if not n:
            raise ValueError("There are no video frames in the selected range.")
        if info.frames is not None and n != count:
            raise RuntimeError(f"Decoded {n} of {count} expected frames. The export was stopped.")
        for writer, path in zip(writers, staged, strict=True):
            if writer.close() != 0:
                raise RuntimeError("Encoding failed. Check free space and the output format.")
            verify_output(path, info, n)
        if cancelled():
            return 0, 0
        for path, (dest, _) in zip(staged, outputs, strict=True):
            os.replace(path, dest)
        return n, edited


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
    from . import gpu

    hwaccel = not args.no_hwaccel and gpu.available()
    nvenc = not args.no_nvenc and gpu.available()
    resident = False
    if hwaccel and nvenc:
        from . import gpu_video

        resident = gpu_video.available()
    outputs = [(args.output, False)]
    if args.side_by_side:
        outputs.append((args.side_by_side, True))
    times = []

    def progress(elapsed: float):
        times.append(elapsed)
        if len(times) % (600 if resident else 120) == 0:
            print(f"  {len(times)} frames, median {np.median(times):.1f} ms/frame (processing only)", flush=True)

    try:
        check_paths(args.input, [dest for dest, _ in outputs])
        info = probe(args.input)
        pipe = _build_pipeline(args, debug_masks=False, device="cuda" if resident else "auto")
        started = time.perf_counter()
        n, edited = export_stream(pipe, args.input, outputs, info, resident=resident, hwaccel=hwaccel, nvenc=nvenc,
                                  start=args.start, duration=args.duration, progress=progress, cancelled=lambda: False)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Export failed. {exc}", file=sys.stderr)
        return 1
    device = "cuda (NVDEC/NVENC, pipelined, proc_ms excludes front stage)" if resident else pipe.device + " (FFmpeg pipes)"
    _print_summary(n, edited, time.perf_counter() - started, times, pipe.name + ("-stream" if resident else ""), device)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cleanfeed", description="All the game. None of the noise.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process", help="process a recorded video file")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--side-by-side")
    ice = p.add_mutually_exclusive_group()
    ice.add_argument("--ice-profile", help="Override the registered profile with samples made by scripts/ice_profile.py")
    ice.add_argument("--auto-ice", action="store_true",
                     help="Experimentally learn repeated ice prints in memory when no registered profile matches")
    ice.add_argument("--no-ice", action="store_true", help="Disable automatic ice sponsor cleanup for this recording")
    p.add_argument("--start", type=float)
    p.add_argument("--duration", type=float)
    p.add_argument("--no-hwaccel", action="store_true")
    p.add_argument("--no-nvenc", action="store_true")
    p.set_defaults(func=cmd_process)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
