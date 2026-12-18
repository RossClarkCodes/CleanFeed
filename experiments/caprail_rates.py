"""False/true positive rates of caprail_occlusion: synthetic (with gt) and the reference-still pan clip."""
import numpy as np

from cleanfeed.foreground import caprail_occlusion
from cleanfeed.geometry import detect_board
from cleanfeed.video import VideoReader
from cleanfeed_eval.synth import generate

for scen in ("static", "board_battle", "thin_objects"):
    tp = fp = fn = n = 0
    for sf in generate(scen, (1280, 720), n_frames=30):
        if sf.shot_type != "wide":
            continue
        g = detect_board(sf.frame_ads)
        if g is None:
            continue
        occ = caprail_occlusion(sf.frame_ads, g)
        xs = np.arange(g.x0, g.x1)
        # ground truth: foreground present in the band's top quarter of that column
        top = np.round(g.board_top).astype(int)
        h = (g.kick_top - g.board_top)
        gt = np.array([sf.fg_mask[max(t - 2, 0):int(t + 0.25 * hh), x].any() for x, t, hh in zip(xs, top, h, strict=True)])
        tp += (occ & gt).sum(); fp += (occ & ~gt).sum(); fn += (~occ & gt).sum(); n += len(xs)
    print(f"{scen:13s} flagged-and-fg {tp}  flagged-no-fg {fp} ({fp / n:.2%} of cols)  fg-missed {fn}")
fl = []
for i, f in enumerate(VideoReader("data/footage/dev/synthetic_pan_from_still.mp4")):
    if i % 30:
        continue
    g = detect_board(f)
    if g is not None:
        fl.append(caprail_occlusion(f, g).mean())
    if i > 330:
        break
print("pan clip (real broadcast still): flagged column fraction per frame", np.round(fl, 3))
