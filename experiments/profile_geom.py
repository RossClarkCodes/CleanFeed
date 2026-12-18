import cProfile
import pstats

import cv2

from cleanfeed.geometry import detect_board
from cleanfeed.video import VideoReader

frames = [f.copy() for f, _ in zip(VideoReader("data/footage/dev/synthetic_pan_from_still.mp4"), range(60), strict=False)]
cv2.setNumThreads(cv2.getNumThreads())
pr = cProfile.Profile()
pr.enable()
for f in frames:
    detect_board(f)
pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(14)
