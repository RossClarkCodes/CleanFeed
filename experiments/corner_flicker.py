"""Compare brief brightness reversals in original, previous and current footage.

Rectify the curved board face using one shared source geometry for all videos.
Reproject adjacent frames with the camera translation. Count excursions of
more than 30 luma levels beyond BOTH neighbours' local 3x5 ranges. Exclude
pixels exhibiting the same excursion in the source. This proxy still includes
registration errors, compression and foreground motion. It cannot grade puck
safety or prove comfort for a viewer.
"""

from __future__ import annotations

import argparse
import json
from collections import deque

import cv2
import numpy as np

from cleanfeed.geometry import detect_board, downscale
from cleanfeed.shots import ShotTracker


def extract(f, g, scale=1.):
    x = (np.arange(g.x0, g.x1, dtype=np.float32) + .5) * scale - .5
    rel = np.linspace(.10, .90, 24, dtype=np.float32)[:, None]
    y = (g.board_top + rel * (g.kick_top - g.board_top) + .5) * scale - .5
    strip = cv2.remap(f, np.broadcast_to(x, y.shape).copy(), y.astype(np.float32), cv2.INTER_LINEAR)
    return cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)


def measure(captures, observations=None, start=0, end=None, *, all_boards=False):
    tracker = ShotTracker()
    recent = deque(maxlen=3)
    counts, samples, peaks = [], 0, []
    n = start
    for video in captures:
        if start:
            video.set(cv2.CAP_PROP_POS_FRAMES, start)
    while end is None or n < end:
        images = [c.read()[1] for c in captures]
        if any(f is None for f in images):
            if not all(f is None for f in images):
                raise ValueError("Videos must have the same number of frames")
            break
        if observations is None:
            s = downscale(images[0])
            cut, (dx, _), _ = tracker.update(s)
            g = detect_board(s, small=s)
        else:
            g, dx, _, cut = observations[n]
        n += 1
        if cut or g is None or abs(dx) > 40:
            recent.clear()
        if g is None or g.width < 64:
            continue
        strips = np.stack([extract(f, g, f.shape[1] / 640) for f in images], axis=2)
        recent.append((g, dx, strips))
        if len(recent) < 3:
            continue
        (a, _, before), (m, da, mid), (b, db, after) = recent
        ia, ib = round(m.x0 - a.x0 - da), round(m.x0 - b.x0 + db)
        lo = max(0, -ia, -ib)
        hi = min(m.width, a.width - ia, b.width - ib)
        if hi - lo < 40:
            continue
        gate = np.ones(hi - lo, bool) if all_boards else (abs(np.gradient(m.kick_top)) > .12)[lo:hi]
        if gate.sum() < 24:
            continue
        x, y = before[:, lo + ia:hi + ia], after[:, lo + ib:hi + ib]
        kernel = np.ones((3, 5), np.uint8)
        low = cv2.erode(cv2.min(x, y), kernel)
        high = cv2.dilate(cv2.max(x, y), kernel)
        middle = mid[:, lo:hi]
        dist = cv2.max(cv2.subtract(low, middle), cv2.subtract(middle, high))
        valid = (dist[:, :, 0] <= 15) & gate[None, :]
        num = ((dist > 30) & valid[..., None]).sum((0, 1))
        counts.append(num[1:])
        samples += int(valid.sum())
        peaks.append((int(num[-1]), n - 2))
    if not samples:
        raise ValueError("No curved panels found")
    return dict(measurable_frames=len(counts), samples=samples, excursions=np.sum(counts, 0).tolist(),
                worst_frames=sorted(peaks, reverse=True)[:5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs=3, help="Original, previous and updated MP4s in frame sync")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int)
    ap.add_argument("--all-boards", action="store_true", help="Count both straight and curved board regions")
    args = ap.parse_args()
    caps = [cv2.VideoCapture(path) for path in args.paths]
    try:
        print(json.dumps(measure(caps, start=args.start, end=args.end, all_boards=args.all_boards), indent=2))
    finally:
        for cap in caps:
            cap.release()

