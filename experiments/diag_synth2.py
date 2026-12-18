"""Attribute residual ad pixels that the compositor left untouched: plate key components vs board-colour rule."""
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
    pl = p.plate
    g = r.debug["geometry"]
    out = r.output.astype(int)
    ad = (sf.ad_mask > 0) & (sf.fg_mask == 0)
    resid = ad & (np.abs(out - sf.frame_clean.astype(int)).max(2) > 24)
    keep = np.zeros(out.shape[:2], bool)
    keep[:, r.debug["keep_cols"]] = True
    unchanged = np.abs(out - sf.frame_ads.astype(int)).max(2) == 0
    ys, xs = np.nonzero(resid & ~keep & unchanged)
    top, bot = g.board_top[xs - g.x0], g.kick_top[xs - g.x0]
    R = pl.plate.shape[0]
    rows = np.clip(((ys - top) / (bot - top) * R).astype(int), 0, R - 1)
    cols = xs - g.x0
    fg = r.debug["fg_strip"][rows, cols]
    print("untouched residual", len(ys), "| in fg_strip", fg.sum(), "| plate not clean", (~pl.clean[rows, cols]).sum(),
          "| age<2", (pl.age[rows, cols] < 2).sum(), "| not in fg (board-colour rule / edge)", (~fg).sum())
    print("rows histogram (strip row):", np.bincount(rows, minlength=R))
    break
