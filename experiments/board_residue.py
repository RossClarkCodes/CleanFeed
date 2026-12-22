"""Compare visible ink in a manually chosen, unobstructed board rectangle.

Use the same aligned crop throughout. Check the source first for occlusions,
rink markings, camera movement and lighting. This proxy is not ad coverage,
board accuracy or foreground safety. Run from the project root, e.g.

python experiments/board_residue.py out/review/source.mp4 out/review/previous.mp4 \
    out/review/CleanFeed-Jets-Blues.mp4 --box 150 122 1050 154 --frames 240
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack

import cv2
import numpy as np


def ink(image: np.ndarray) -> np.ndarray:
    return (np.ptp(image, axis=2) > 45) | (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 140)


def measure(paths, rect, count):
    left, top, right, bottom = rect
    totals = np.zeros(len(paths), dtype=np.int64)
    with ExitStack() as stack:
        videos = [cv2.VideoCapture(path) for path in paths]
        for video in videos:
            stack.callback(video.release)
        for i in range(count):
            masks = []
            for path, video in zip(paths, videos, strict=True):
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"Cannot read frame {i} from {path}")
                if not (0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
                    raise ValueError(f"Invalid rectangle for {path}")
                masks.append(ink(frame[top:bottom, left:right]))
            totals += [np.count_nonzero(masks[0] & mask) for mask in masks]
    if not totals[0]:
        raise ValueError("Source crop contains no ink samples")
    return {
        "paths": paths,
        "box_xyxy": rect,
        "frames": count,
        "dark_or_coloured_samples_remaining": totals.tolist(),
        "fraction_neutralized": (1 - totals[1:] / totals[0]).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=3, help="Source, previous output and new output")
    parser.add_argument("--box", nargs=4, type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(measure(args.paths, args.box, args.frames), indent=2))

