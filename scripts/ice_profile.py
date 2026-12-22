"""Calibrate one camera from clear, isolated examples of printed ice sponsors."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from cleanfeed.ice import WIDTH, IceCleaner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--box", action="append", type=int, nargs=5, required=True,
                        metavar=("FRAME", "X", "Y", "W", "H"), help="Zero-based frame, crop in original pixels")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("Choose a new .npz file inside the local footage or output directory.")
    cap = cv2.VideoCapture(args.video)
    samples = []
    try:
        for i, (frame, x, y, w, h) in enumerate(args.box, 1):
            if min(frame, x, y) < 0 or min(w, h) < 1:
                parser.error(f"Invalid box {i}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok or x+w > image.shape[1] or y+h > image.shape[0]:
                parser.error(f"Cannot read box {i} at frame {frame}")
            scale = WIDTH / image.shape[1]
            tile = cv2.resize(image[y:y+h, x:x+w], (max(1, round(w*scale)), max(1, round(h*scale))),
                              interpolation=cv2.INTER_AREA)
            try:
                IceCleaner([tile])
            except ValueError as e:
                parser.error(f"Box {i}: {e}")
            samples.append(tile)
    finally:
        cap.release()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, *samples)
    print(f"Saved {len(samples)} local reference crops to {args.output}")


if __name__ == "__main__":
    main()
