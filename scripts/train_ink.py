"""Fit a lightweight board-exposure classifier from reviewed training spans.

Rows use a rectified preview of width 640 plus a 56 px legend. Each line
records the frame key, clear start/end pairs, then | and foreground pairs.
The cache contains just the unpainted 80-row context, kick occlusion, height,
and baseline model logits. Never point the script at evaluation footage.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from cleanfeed.ink import features


def examples(cache, spans):
    indices = {}
    for line in spans.read_text(encoding="utf8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, ranges = line.split(" ", 1)
        game = int(name.split("-")[0])
        indices[game] = indices.get(game, 0) + 1
        with np.load(cache / (name + ".npz"), allow_pickle=False) as row:
            x = features(row["context"], row["score"], row["occ"], float(np.median(row["height"])))
        labels = np.full(len(x), -1, np.int8)
        for category, span in enumerate(ranges.split("|")):
            for a, b in np.asarray(span.split(), dtype=int).reshape(-1, 2):
                lo, hi = round((a - 56) * len(x) / 640), round((b - 56) * len(x) / 640)
                if not 0 <= lo < hi <= len(x) or (labels[lo:hi] != -1).any():
                    raise ValueError(f"Invalid or overlapping span in {name}")
                labels[lo:hi] = category
        # Reserve every fourth annotated picture within each game. These are
        # frame-level diagnostics only, not independent held-out games.
        yield name, indices[game] % 4 == 0, x, labels


def fit(cache, spans, output):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(214)
    cv2.setNumThreads(1)
    rows = list(examples(cache, spans))
    groups = []
    for val in (False, True):
        part = [(x[y >= 0], y[y >= 0]) for _, v, x, y in rows if v == val]
        x, y = (np.concatenate(a) for a in zip(*part, strict=True))
        print("diagnostic" if val else "training", len(part), "pictures", np.bincount(y), flush=True)
        groups.append((torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))))
    (x, y), (vx, vy) = groups
    mu, std = x.mean(0), x.std(0).clamp_min(.01)
    z = (x - mu) / std
    model = nn.Sequential(nn.Linear(z.shape[1], 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.012)
    neg, pos = [torch.where(y == k)[0] for k in range(2)]
    for _ in range(700):
        batch = torch.cat([c[torch.randint(len(c), (384,))] for c in (neg, pos)])
        data = z[batch] + .055 * torch.randn_like(z[batch])
        loss = nn.functional.binary_cross_entropy_with_logits(model(data).ravel(), y[batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = model((vx - mu) / std).ravel()
        for th in (-2., -3., -4., -5., -6., -8.):
            print("logit", th, "clear column recall", float((p[vy == 0] < th).float().mean()),
                  "foreground columns classified as clear", int((p[vy == 1] < th).sum()), "/", int(vy.sum()))
        params = {}
        for i, layer in enumerate(model[::2]):
            w, b = layer.weight.T, layer.bias
            if not i:
                w = w / std[:, None]
                b = b - mu @ w
            params[f"w{i}"] = w.contiguous().numpy()
            params[f"b{i}"] = b.contiguous().numpy()
    with output.open("xb") as f:
        np.savez_compressed(f, **params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("spans", type=Path)
    parser.add_argument("output", type=Path)
    fit(**vars(parser.parse_args()))
