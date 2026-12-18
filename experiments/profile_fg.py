"""Time the pieces of the foreground+plate stage on the GPU path."""
import time

import numpy as np
import torch

from cleanfeed.foreground import keep_columns, kickplate_occlusion
from cleanfeed.frames import GpuFrame
from cleanfeed.geometry import detect_board
from cleanfeed.gpu_video import GpuVideoReader
from cleanfeed.plate import PLATE_ROWS
from cleanfeed.plate_gpu import GpuAdPlate

frames = list(GpuVideoReader("data/footage/dev/synthetic_pan_from_still.mp4", max_frames=150))
pl = GpuAdPlate()
st: dict[str, list[float]] = {}


def tick(name, t0):
    torch.cuda.synchronize()
    st.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
    return time.perf_counter()


for i, f in enumerate(frames):
    acc = GpuFrame(f)
    g = detect_board(None, small=acc.small(640)) if False else None
    from cleanfeed.geometry import downscale  # noqa: F401
    small = acc.small(640)
    g = detect_board(small, small=small)
    if g is None:
        continue
    # geometry from the small frame is in small coords when given an array; use the pipeline instead
    break
from cleanfeed.pipeline import build_default

p = build_default(device="cuda", debug_masks=False)
geoms = []
for f in frames:
    r = p.process_gpu(f)
    geoms.append(r.debug.get("geometry") if r.debug else None)
for f, g in zip(frames, geoms, strict=True):
    if g is None:
        continue
    acc = GpuFrame(f)
    torch.cuda.synchronize()
    t = time.perf_counter()
    occ = kickplate_occlusion(acc, g)
    t = tick("occlusion", t)
    wide, _ = keep_columns(acc, g, occ=occ)
    t = tick("keep_cols", t)
    s = acc.sample_strip_t(g, PLATE_ROWS)
    t = tick("strip", t)
    pl.update(s, g.x0, 0.0, exclude_cols=wide[g.x0:g.x1])
    t = tick("plate", t)
for k, v in st.items():
    print(f"{k:10s} p50 {np.median(v):6.2f} p95 {np.percentile(v, 95):6.2f}")
