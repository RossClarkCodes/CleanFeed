"""Compare brief luma excursions in matching plays from two full-frame exports.

Start offsets count video frames from zero. Run once per continuous passage.
The statistic can include player motion or compression, and misses slow fades.
"""

import argparse
import json
import subprocess
from collections import deque
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import numpy as np

from cleanfeed.video import FFMPEG, probe

_KERNEL = np.ones((3, 5), np.uint8)


def _read(path, first, fps, frames):
    args = [FFMPEG, "-v", "error", "-nostdin", "-threads", "1", "-ss", f"{first / float(fps):.8f}",
            "-i", str(path), "-filter_threads", "1", "-vf", "scale=640:360:flags=area,format=gray",
            "-frames:v", str(frames), "-f", "rawvideo", "-"]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as p:
        try:
            for j in range(frames):
                raw = p.stdout.read(640 * 360)
                if len(raw) != 640 * 360:
                    raise ValueError(f"{path} ended before frame {first + j}")
                yield np.frombuffer(raw, np.uint8).reshape(360, 640)
            if p.wait():
                raise ValueError(f"Failed to decode {path}")
        finally:
            if p.poll() is None:
                p.kill()


def _excursion(a, b, c):
    upper = cv2.dilate(cv2.max(a, c), _KERNEL)
    lower = cv2.erode(cv2.min(a, c), _KERNEL)
    return cv2.max(cv2.subtract(b, upper), cv2.subtract(lower, b))


def measure(triples):
    history = deque(maxlen=3)
    counts = []
    for triple in triples:
        history.append(triple)
        if len(history) == 3:
            raw, old, new = (_excursion(*v) for v in zip(*history, strict=True))
            counts.append([np.count_nonzero((raw <= 12) & (edit > 30)) for edit in (old, new)])
    if not counts:
        raise ValueError("At least three aligned frames are required")
    return np.asarray(counts)


def summary(column, start):
    return {"isolated_samples": int(column.sum()), "frames_at_least_100": int((column >= 100).sum()),
            "max_samples": int(column.max()), "peak_frame": int(column.argmax()) + 1 + start if column.max() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "updated"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--offsets", type=int, nargs=3, default=(0, 0, 0), metavar=("RAW", "PREVIOUS", "UPDATED"))
    parser.add_argument("--frames", type=int, required=True)
    opt = parser.parse_args()
    if min(opt.offsets) < 0 or opt.frames < 3:
        parser.error("Use nonnegative frame offsets and at least three frames")
    paths = (opt.source, opt.previous, opt.updated)
    rates = {probe(str(path)).fps for path in paths}
    if len(rates) != 1:
        parser.error("Use clips with the same constant frame rate")
    rate = rates.pop()
    with ExitStack() as stack:
        clips = [stack.enter_context(closing(_read(p, s, rate, opt.frames)))
                 for p, s in zip(paths, opt.offsets, strict=True)]
        result = measure(zip(*clips, strict=True))
    print(json.dumps({"evaluated_frames": len(result), "previous": summary(result[:, 0], opt.offsets[1]),
                      "updated": summary(result[:, 1], opt.offsets[2])}, indent=2))


if __name__ == "__main__":
    main()
