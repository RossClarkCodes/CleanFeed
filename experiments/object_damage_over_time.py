"""Per-frame altered fraction of the worst objects in a scenario."""
import sys

import numpy as np

from cleanfeed.pipeline import build_default
from cleanfeed_eval.synth import generate

scen, size = sys.argv[1], sys.argv[2]
w, h = map(int, size.split("x"))
nf = int(sys.argv[3]) if len(sys.argv) > 3 else 90
p = build_default(device="cpu")
rows = []
for sf in generate(scen, (w, h), n_frames=nf):
    r = p.process(sf.frame_ads)
    alt = np.abs(r.output.astype(int) - sf.frame_ads.astype(int)).max(2) > 6
    alt &= np.abs(r.output.astype(int) - sf.frame_clean.astype(int)).max(2) > 6
    for oid in np.unique(sf.fg_instances):
        if oid == 0:
            continue
        m = sf.fg_instances == oid
        if m.sum() < 20:
            continue
        f = (alt & m).sum() / m.sum()
        if f > 0.02:
            rows.append((sf.index, sf.frame_in_shot, oid, sf.objects[oid].kind, round(float(f), 3)))
print("frame,in_shot,obj,kind,altered")
for rrow in rows:
    print(*rrow)
