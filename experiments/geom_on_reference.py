"""Run board geometry detection on the reference still (upscaled to 1080p) and draw the result."""
import time

import cv2
import numpy as np

from cleanfeed.geometry import detect_board

a = cv2.imread("data/reference/broadcast_ads.jpg")
f = cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_CUBIC)
t = time.perf_counter()
for _ in range(10):
    g = detect_board(f)
dt = (time.perf_counter() - t) / 10 * 1000
print(f"detect_board: {dt:.1f} ms/frame (CPU), conf={g.confidence:.2f} x=[{g.x0},{g.x1}) evidence={g.evidence.mean():.2f}")
vis = f.copy()
m = g.band_mask(f.shape[:2])
vis[m > 0] = (0.5 * vis[m > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
xs = np.arange(g.x0, g.x1)
for arr, col in ((g.kick_top, (0, 255, 0)), (g.board_top, (255, 255, 0)), (g.kick_bottom, (0, 128, 255))):
    pts = np.stack([xs, arr], 1).round().astype(np.int32)
    cv2.polylines(vis, [pts], False, col, 1)
miss = xs[~g.evidence]
for x in miss[::4]:
    cv2.circle(vis, (int(x), int(g.kick_top[x - g.x0])), 2, (0, 0, 255), -1)
cv2.imwrite("out/geom_ref.png", vis)
cv2.imwrite("out/geom_ref_crop.png", vis[180:720, 0:1920])
