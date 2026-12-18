"""cProfile the GPU-resident path (process_gpu) on 120 frames of the pan clip."""
import cProfile
import pstats

import torch

from cleanfeed.gpu_video import GpuVideoReader
from cleanfeed.pipeline import build_default

frames = list(GpuVideoReader("data/footage/dev/synthetic_pan_from_still.mp4", max_frames=120))
p = build_default(device="cuda", debug_masks=False)
for f in frames[:10]:
    p.process_gpu(f)
p.reset()
pr = cProfile.Profile()
pr.enable()
for f in frames:
    p.process_gpu(f)
torch.cuda.synchronize()
pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(18)
