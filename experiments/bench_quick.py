"""Quick per-stage timing on the pan clip for cpu vs cuda pipelines (processing only, no codec)."""
import sys

import numpy as np

from cleanfeed.pipeline import build_default
from cleanfeed.video import VideoReader

frames = [f.copy() for f, _ in zip(VideoReader("data/footage/dev/synthetic_pan_from_still.mp4"), range(120), strict=False)]
for dev in sys.argv[1:] or ["cpu", "cuda"]:
    p = build_default(device=dev, debug_masks=False)
    for f in frames[:10]:
        p.process(f)  # warm-up
    p.reset()
    stages = {}
    outs = []
    for f in frames:
        r = p.process(f)
        outs.append(r.output)
        for k, v in r.timings_ms.items():
            stages.setdefault(k, []).append(v)
    print(f"[{p.name}] frames={len(frames)}")
    for k, v in stages.items():
        a = np.array(v)
        print(f"  {k:12s} mean {a.mean():6.2f}  p50 {np.median(a):6.2f}  p95 {np.percentile(a, 95):6.2f}  max {a.max():6.2f} ms")
    np.save(f"out/bench_quick_{dev}.npy", np.stack(outs[::20]))
