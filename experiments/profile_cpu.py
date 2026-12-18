"""cProfile the classical pipeline on 60 frames of the pan clip (CPU)."""
import cProfile
import pstats

from cleanfeed.pipeline import build_default
from cleanfeed.video import VideoReader

frames = []
for i, f in enumerate(VideoReader("data/footage/dev/synthetic_pan_from_still.mp4")):
    frames.append(f.copy())
    if i >= 59:
        break
p = build_default()
pr = cProfile.Profile()
pr.enable()
for f in frames:
    p.process(f)
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(28)
