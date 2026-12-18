"""Per-stage timings of process_gpu over the pan clip."""
import numpy as np

from cleanfeed.gpu_video import GpuVideoReader
from cleanfeed.pipeline import build_default

frames = list(GpuVideoReader("data/footage/dev/synthetic_pan_from_still.mp4", max_frames=180))
p = build_default(device="cuda", debug_masks=False)
for f in frames[:10]:
    p.process_gpu(f)
p.reset()
st = {}
for f in frames:
    for k, v in p.process_gpu(f).timings_ms.items():
        st.setdefault(k, []).append(v)
for k, v in st.items():
    print(f"{k:12s} p50 {np.median(v):6.2f}  p95 {np.percentile(v, 95):6.2f}")
