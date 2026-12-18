"""Why does ad residue survive on synthetic frames? Attribute each residual ad pixel to a mechanism."""
import sys

import numpy as np

from cleanfeed.pipeline import build_default
from cleanfeed_eval.synth import generate

scen = sys.argv[1] if len(sys.argv) > 1 else "static"
p = build_default(device="cpu")
for sf in generate(scen, (640, 360), n_frames=40):
    r = p.process(sf.frame_ads)
    if sf.frame_in_shot < 20:
        continue
    out = r.output.astype(int)
    ad = (sf.ad_mask > 0) & (sf.fg_mask == 0)
    resid = ad & (np.abs(out - sf.frame_clean.astype(int)).max(2) > 24)
    if not r.edited:
        print(sf.index, "not edited conf", r.confidence)
        continue
    g = r.debug["geometry"]
    band = g.band_mask(out.shape[:2]) > 0
    keep = np.zeros(out.shape[:2], bool)
    keep[:, r.debug["keep_cols"]] = True
    unchanged = np.abs(out - sf.frame_ads.astype(int)).max(2) == 0
    print(f"f{sf.index} ad px {ad.sum()} residual {resid.sum()} | outside band {(resid & ~band).sum()} "
          f"| keep-cols {(resid & band & keep).sum()} | untouched other {(resid & band & ~keep & unchanged).sum()} "
          f"| partially changed {(resid & band & ~keep & ~unchanged).sum()}")
    bm = sf.board_mask > 0
    ys = np.where(bm.any(1))[0]
    print("   gt board rows", ys.min(), ys.max(), " detected band rows",
          np.where(band.any(1))[0].min(), np.where(band.any(1))[0].max())
    if sf.index > 24:
        break
