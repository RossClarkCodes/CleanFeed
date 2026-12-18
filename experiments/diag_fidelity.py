"""Board fidelity: error of repainted board pixels vs the clean ground truth, by board row position."""
import sys

import numpy as np

from cleanfeed.pipeline import build_default
from cleanfeed_eval.synth import generate

scen = sys.argv[1] if len(sys.argv) > 1 else "static"
p = build_default(device="cpu")
for sf in generate(scen, (640, 360), n_frames=30):
    r = p.process(sf.frame_ads)
    if sf.frame_in_shot != 25 or not r.edited:
        continue
    out, clean, inp = (a.astype(int) for a in (r.output, sf.frame_clean, sf.frame_ads))
    vis = (sf.board_mask > 0) & (sf.fg_mask == 0)
    changed = np.abs(out - inp).max(2) > 0
    err = np.abs(out - clean).max(2)
    se = ((out - clean) ** 2).mean(2)
    for name, m in (("visible board", vis), ("repainted", vis & changed), ("untouched", vis & ~changed)):
        mse = se[m].mean()
        print(f"{name:14s} px {m.sum():6d}  mean|err| {err[m].mean():6.2f}  p95 {np.percentile(err[m], 95):6.1f}"
              f"  PSNR {10 * np.log10(255**2 / max(mse, 1e-9)):5.1f}")
    # by row inside board
    ys, xs = np.nonzero(vis & changed)
    cols = sorted(set(xs))
    bm = sf.board_mask > 0
    top = {x: np.argmax(bm[:, x]) for x in cols}
    h = {x: bm[:, x].sum() for x in cols}
    rel = np.array([(y - top[x]) / max(h[x], 1) for y, x in zip(ys, xs, strict=True)])
    e = err[ys, xs]
    for lo in np.arange(0, 1, 0.1):
        m = (rel >= lo) & (rel < lo + 0.1)
        if m.any():
            print(f"  rows {lo:.1f}-{lo + .1:.1f}: mean|err| {e[m].mean():6.1f}  n {m.sum()}")
    print("clean board sample BGR (mid row):", sf.frame_clean[ys[len(ys) // 2], xs[len(xs) // 2]],
          " output:", r.output[ys[len(ys) // 2], xs[len(xs) // 2]])
    break
