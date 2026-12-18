"""Crop input / output / object mask around one object at one frame (x3 zoom)."""
import sys

import cv2
import numpy as np

from cleanfeed.pipeline import build_default
from cleanfeed_eval.synth import generate

scen, size, oid, fidx = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
w, h = map(int, size.split("x"))
p = build_default(device="cpu")
for sf in generate(scen, (w, h), n_frames=fidx + 1):
    r = p.process(sf.frame_ads)
    if sf.index != fidx:
        continue
    m = sf.fg_instances == oid
    ys, xs = np.nonzero(m)
    print("object", oid, sf.objects[oid], "bbox y", ys.min(), ys.max(), "x", xs.min(), xs.max())
    g = r.debug["geometry"]
    xm = int(np.median(xs))
    print("band at x", xm, "board_top", g.board_top[xm - g.x0], "kick_top", g.kick_top[xm - g.x0])
    y0, y1 = max(ys.min() - 30, 0), min(ys.max() + 30, h)
    x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 40, w)
    altered = (np.abs(r.output.astype(int) - sf.frame_ads.astype(int)).max(2) > 6) & m
    vis = sf.frame_ads.copy()
    vis[m] = (0, 255, 0)
    vis[altered] = (0, 0, 255)
    crops = [sf.frame_ads[y0:y1, x0:x1], r.output[y0:y1, x0:x1], vis[y0:y1, x0:x1]]
    out = np.hstack([cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST) for c in crops])
    cv2.imwrite("out/eval/object_view.png", out)
    break
