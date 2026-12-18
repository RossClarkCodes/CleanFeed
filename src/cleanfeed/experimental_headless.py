"""Local CPU diagnostic. Experimental gate reports evidence but never repaints frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .geometry import detect_board, downscale
from .pipeline import build_default
from .shots import ShotTracker

if TYPE_CHECKING:
    from .api import FrameResult

N_FRAMES = 36
SOURCE_SIZE = (1280, 720)
PANE_SIZE = (640, 360)
DIAGNOSTIC_SIZE = (1920, 468)
MAX_START_FRAME = 60_000


def _command(args: list[str], data: bytes | None = None) -> tuple[bytes, bytes]:
    result = subprocess.run(
        args,
        input=data,
        stdin=subprocess.DEVNULL if data is None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=180,
    )
    return result.stdout, result.stderr


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def native_frames(ffmpeg: str, source: Path, start_frame: int) -> tuple[np.ndarray, list[int]]:
    """Select consecutive decoded ordinals from the first video stream, without seek rounding."""
    if not 0 <= start_frame <= MAX_START_FRAME:
        raise ValueError(f"--start-frame must be between 0 and {MAX_START_FRAME}")
    end = start_frame + N_FRAMES - 1
    filters = rf"select=between(n\,{start_frame}\,{end}),showinfo"
    raw, log = _command(
        [
            ffmpeg,
            "-nostdin", "-hide_banner", "-loglevel", "info", "-noautorotate",
            "-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,webm,avi",
            "-threads", "1", "-i", str(source), "-map", "0:v:0",
            "-vf", filters, "-fps_mode", "passthrough", "-frames:v", str(N_FRAMES),
            "-threads", "1", "-c:v", "rawvideo", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]
    )
    pattern = r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:.*?\bs:(\d+)x(\d+)\b"
    found = [tuple(map(int, row)) for row in re.findall(pattern, log.decode("utf-8", "replace"))]
    w, h = SOURCE_SIZE
    if (
        len(found) != N_FRAMES
        or len(raw) != N_FRAMES * w * h * 3
        or any((n, x, y) != (i, w, h) for i, (n, _, x, y) in enumerate(found))
    ):
        raise ValueError(f"Input needs {N_FRAMES} consecutive native 1280x720 frames at the requested ordinal.")
    pts = [entry[1] for entry in found]
    if any(a >= b for a, b in zip(pts, pts[1:], strict=False)):
        raise ValueError("Decoded video timestamps are not strictly increasing.")
    return np.frombuffer(raw, np.uint8).reshape(N_FRAMES, h, w, 3), pts


def _upper_motion(previous: np.ndarray, current: np.ndarray, y_limit: int) -> tuple[float, float] | None:
    """Look for agreement in two disjoint textured background tiles, above the detected boards."""
    h, w = previous.shape
    tw, th = int(0.15 * w), int(0.11 * h)
    y = min(y_limit - th - 10, int(0.18 * h))
    if y < 18 or th < 18:
        return None
    template_src = previous.astype(np.float32)
    template_dst = current.astype(np.float32)
    template_src -= cv2.GaussianBlur(template_src, (0, 0), 1.4)
    template_dst -= cv2.GaussianBlur(template_dst, (0, 0), 1.4)
    shifts = []
    for frac in (0.24, 0.74):
        x = int(w * frac) - tw // 2
        ref = template_src[y : y + th, x : x + tw]
        if ref.std() < 2.5:
            return None
        sx, sy = x - 28, y - 11
        area = template_dst[sy : y + th + 11, sx : x + tw + 28]
        ncc = cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(ncc)
        ncc[max(0, v - 4) : v + 5, max(0, u - 5) : u + 6] = -1
        if peak < 0.68 or peak - float(ncc.max()) < 0.09:
            return None
        shifts.append((sx + u - x, sy + v - y))
    a, b = shifts
    if abs(a[0] - b[0]) > 2 or abs(a[1] - b[1]) > 2:
        return None
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


class MotionWitness:
    """Record preliminary pan evidence; no state ever authorizes an edit."""

    def __init__(self) -> None:
        self.shots = ShotTracker()
        self.previous: np.ndarray | None = None
        self.previous_geometry = None

    def update(self, source: np.ndarray) -> str:
        small = downscale(source, 640)
        cut, _, _ = self.shots.update(small, SOURCE_SIZE)
        current = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        geometry = detect_board(source, 640, small)
        prev, old_geometry = self.previous, self.previous_geometry
        self.previous, self.previous_geometry = current, geometry
        if cut:
            return "CUT OR FIRST FRAME"
        if (
            geometry is None
            or old_geometry is None
            or geometry.confidence < 0.6
            or geometry.width < SOURCE_SIZE[0] * 0.45
            or float(geometry.evidence.mean()) < 0.5
        ):
            return "BOARD GEOMETRY UNCONFIRMED"
        if prev is None:
            return "MOTION HISTORY UNAVAILABLE"
        motion = _upper_motion(prev, current, int(np.percentile(geometry.board_top, 10) * 0.5))
        if motion is None or abs(motion[0]) < 2 or abs(motion[0]) > 26 or abs(motion[1]) > 6:
            return "SUPPORTED CAMERA PAN UNCONFIRMED"
        shifted = old_geometry.shifted(2 * motion[0], 2 * motion[1], width=SOURCE_SIZE[0])
        lo, hi = max(geometry.x0, shifted.x0), min(geometry.x1, shifted.x1)
        if hi - lo < 0.6 * geometry.width:
            return "TRACKED BOARD OVERLAP UNCONFIRMED"
        a, b = slice(lo - geometry.x0, hi - geometry.x0), slice(lo - shifted.x0, hi - shifted.x0)
        cap = np.abs(geometry.board_top[a] - shifted.board_top[b])
        kick = np.abs(geometry.kick_top[a] - shifted.kick_top[b])
        if np.median(cap) > 5 or np.median(kick) > 4:
            return "RAIL AND CAMERA MOTION DISAGREE"
        return "PAN EVIDENCE / REPAINT DISABLED"


def verified_baseline(source: np.ndarray, result: FrameResult) -> tuple[np.ndarray, str, int]:
    """Display genuine Stock or retain the source if Stock contradicts its own inferred bounds."""
    if result.output.shape != source.shape or result.output.dtype != source.dtype:
        raise ValueError("Stock returned incompatible frame shape or type.")
    changes = np.any(result.output != source, axis=2)
    count = int(np.count_nonzero(changes))
    if not count:
        return source, "UNCHANGED", 0
    mask_is_usable = result.board_mask is not None and result.board_mask.shape == changes.shape
    if result.shot_cut or not mask_is_usable or np.any(result.board_mask[changes] == 0):
        return source, "WITHHELD: OUTSIDE INFERRED BOUNDARY OR CUT", count
    return result.output, "EDITED / NOT VALIDATED", count


def _panel(
    source: np.ndarray, stock: np.ndarray, index: int, stock_message: str, witness: str, playback_fps: int
) -> np.ndarray:
    dw, dh = DIAGNOSTIC_SIZE
    pw, ph = PANE_SIZE
    canvas = np.full((dh, dw, 3), (19, 22, 30), np.uint8)

    def ink(label: str, x: int, y: int, scale: float = 0.58) -> None:
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (232, 235, 242), 1, cv2.LINE_AA)

    ink("CLEANFEED / HEADLESS DIAGNOSTIC", 17, 30, 0.84)
    ink(f"Source ordinal: {index} / Comparison playback: {playback_fps} fps / No verified cleanup", 17, 54)
    for j, (frame, name) in enumerate(((source, "ORIGINAL"), (stock, "STOCK BASELINE"), (source, "EXPERIMENTAL GATE"))):
        x = j * pw
        canvas[91 : 91 + ph, x : x + pw] = cv2.resize(frame, PANE_SIZE, interpolation=cv2.INTER_AREA)
        ink(name, x + 13, 79, 0.73)
    ink("UNCHANGED INPUT", 13, 464, 0.49)
    ink(stock_message, pw + 13, 464, 0.49)
    ink(witness, 2 * pw + 13, 464, 0.49)
    return canvas


def compare(frames: np.ndarray, start_frame: int, fps: int) -> tuple[list[np.ndarray], list[dict]]:
    """Run the normal CPU Stock on originals and produce an intentionally non-painting third pane."""
    if frames.shape != (N_FRAMES, SOURCE_SIZE[1], SOURCE_SIZE[0], 3) or frames.dtype != np.uint8:
        raise ValueError("Expected exactly 36 native BGR frames.")
    processor = build_default(device="cpu", debug_masks=True)
    motion = MotionWitness()
    diagnostic = []
    telemetry = []
    for i, frame in enumerate(frames):
        sealed = hashlib.sha256(frame.tobytes()).digest()
        result = processor.process(frame)
        baseline, status, changes = verified_baseline(frame, result)
        gate = motion.update(frame)
        if hashlib.sha256(frame.tobytes()).digest() != sealed:
            raise RuntimeError("A processor mutated the original frame.")
        ordinal = start_frame + i
        diagnostic.append(_panel(frame, baseline, ordinal, status, gate, fps))
        telemetry.append(
            {
                "source_ordinal": ordinal,
                "stock_cut": bool(result.shot_cut),
                "stock_proposed_changed_pixels": changes,
                "stock_panel_status": status,
                "experimental_gate": gate,
                "experimental_changed_pixels": 0,
            }
        )
    return diagnostic, telemetry


def encode(ffmpeg: str, ffprobe: str, frames: list[np.ndarray], fps: int) -> bytes:
    """Encode in memory, then independently count and decode before a possible file write."""
    w, h = DIAGNOSTIC_SIZE
    if len(frames) != N_FRAMES or any(x.shape != (h, w, 3) or x.dtype != np.uint8 for x in frames):
        raise ValueError("Comparison layout or frame count changed.")
    packed, _ = _command(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0",
            "-an", "-frames:v", str(N_FRAMES), "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "16", "-pix_fmt", "yuv420p", "-threads", "2",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1",
        ],
        b"".join(frame.tobytes() for frame in frames),
    )
    if not packed or packed[4:8] != b"ftyp":
        raise ValueError("Encoder did not return an MP4.")
    info, _ = _command([ffprobe, "-v", "error", "-count_frames", "-show_streams", "-of", "json", "pipe:0"], packed)
    streams = json.loads(info)["streams"]
    if len(streams) != 1:
        raise ValueError("Diagnostic must contain exactly one silent video stream.")
    stream = streams[0]
    if (
        stream.get("codec_name") != "h264"
        or (stream.get("width"), stream.get("height")) != (w, h)
        or stream.get("r_frame_rate") != f"{fps}/1"
        or int(stream.get("nb_read_frames", 0)) != N_FRAMES
    ):
        raise ValueError("Encoded diagnostic failed stream verification.")
    raw, _ = _command(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-map", "0:v:0",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-threads", "1", "pipe:1",
        ],
        packed,
    )
    if len(raw) != N_FRAMES * w * h * 3:
        raise ValueError("Readback frame count differs.")
    decoded = np.frombuffer(raw, np.uint8).reshape(N_FRAMES, h, w, 3)
    if any(float(cv2.absdiff(a, b).mean()) > 10 for a, b in zip(decoded, frames, strict=True)):
        raise ValueError("Lossy readback differs excessively from the intended comparison.")
    return packed


def _write_new(path: Path, packed: bytes) -> None:
    identity = None
    try:
        with path.open("xb") as stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if stream.write(packed) != len(packed):
                raise OSError("Partial MP4 write.")
            stream.flush()
            os.fsync(stream.fileno())
        if _identity(path)[:2] != identity or _file_sha256(path) != hashlib.sha256(packed).hexdigest():
            raise OSError("New MP4 did not match the verified in-memory encode.")
    except OSError:
        if identity is not None and path.is_file() and not path.is_symlink() and _identity(path)[:2] == identity:
            path.unlink()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local 1280x720 video you are authorized to process.")
    parser.add_argument("--start-frame", type=int, default=0, help="Zero-based decoded frame index (no keyframe seek).")
    parser.add_argument("--fps", choices=(6, 12, 15, 24), type=int, default=12, help="Comparison playback FPS.")
    parser.add_argument("--output", type=Path, required=True, help="A new local MP4 path. Never overwritten.")
    args = parser.parse_args(argv)
    try:
        source = args.source.resolve(strict=True)
        output = args.output.absolute()
        if (
            not source.is_file()
            or source.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}
            or output.suffix.lower() != ".mp4"
            or output.exists()
            or output.is_symlink()
        ):
            raise ValueError("Choose a local MP4, MOV, MKV, WebM, or AVI input and a new .mp4 output path.")
        if not output.parent.is_dir():
            raise ValueError("Output directory must already exist.")
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if ffmpeg is None or ffprobe is None:
            raise ValueError("FFmpeg with libx264 and ffprobe must be on PATH.")
        cv2.setNumThreads(1)
        original_identity, original_sha = _identity(source), _file_sha256(source)
        frames, pts = native_frames(ffmpeg, source, args.start_frame)
        comparison, report = compare(frames, args.start_frame, args.fps)
        packed = encode(ffmpeg, ffprobe, comparison, args.fps)
        if _identity(source) != original_identity or _file_sha256(source) != original_sha:
            raise OSError("The input changed during the diagnostic; no output was written.")
        _write_new(output, packed)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Diagnostic not saved: {exc}\n")
    print(json.dumps({
        "output": str(output),
        "source_pts_range_in_decoder_units": [pts[0], pts[-1]],
        "frames": report,
        "silent": True,
        "comparison_fps": args.fps,
        "experimental_repaint_enabled": False,
        "stock_cleanup_or_foreground_safety_validated": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
