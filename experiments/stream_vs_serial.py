"""Throughput of serial process_gpu vs pipelined process_gpu_stream; outputs must be identical."""
import time

import torch

from cleanfeed.gpu_video import GpuVideoReader
from cleanfeed.pipeline import build_default

frames = list(GpuVideoReader("data/footage/dev/synthetic_pan_from_still.mp4", max_frames=300))
res = {}
for mode in ("serial", "stream", "serial", "stream"):
    p = build_default(device="cuda", debug_masks=False)
    for f in frames[:5]:
        p.process_gpu(f)
    p.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = []
    if mode == "serial":
        for f in frames:
            outs.append(p.process_gpu(f).output)
    else:
        for _, r in p.process_gpu_stream(frames):
            outs.append(r.output)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"{mode:6s} {len(frames) / dt:6.1f} fps  ({dt / len(frames) * 1e3:5.2f} ms/frame)")
    res[mode] = outs
same = all(torch.equal(a, b) for a, b in zip(res["serial"], res["stream"], strict=True))
print("identical outputs:", same)
