"""Run the default pipeline on the reference still (upscaled to 1080p); save before/after."""
import cv2
import numpy as np

from cleanfeed.pipeline import build_default

a = cv2.imread("data/reference/broadcast_ads.jpg")
f = cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_CUBIC)
p = build_default()
for _ in range(3):
    r = p.process(f)
print("edited", r.edited, "conf", round(r.confidence, 2), {k: round(v, 1) for k, v in r.timings_ms.items()})
diff = (np.abs(r.output.astype(int) - f.astype(int)).max(axis=2) > 2)
print("changed px outside board mask:", int((diff & (r.board_mask == 0)).sum()))
cv2.imwrite("out/pipe_ref.png", np.vstack([f[150:620], r.output[150:620]]))
