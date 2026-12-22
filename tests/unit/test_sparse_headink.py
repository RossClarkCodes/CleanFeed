"""Packed history samples must preserve the ink decisions at interval boundaries."""

import cv2
import numpy as np

from cleanfeed.consensus import _blocks
from cleanfeed.headink import _evidence


def test_packed_votes_match_full_width_including_silhouette_margin():
    rng = np.random.default_rng(1701)
    y = rng.integers(20, 240, (32, 920), np.uint8)
    past = np.roll(y, 3, axis=1)
    visible = np.where(rng.random(y.shape) < .86, 255, 0).astype(np.uint8)
    top = np.linspace(173, 230, y.shape[1])
    kick = top + np.linspace(31, 40, y.shape[1])
    ref = past, visible, 0, top, kick
    marks = np.zeros((1, y.shape[1]), np.uint8)
    marks[0, [0, 4, 122, 237, 239, 401, 756, 919]] = 1
    cols = np.flatnonzero(cv2.dilate(marks, np.ones((1, 15), np.uint8))[0])
    required = cv2.dilate(marks, np.ones((1, 5), np.uint8))[0].astype(bool)
    args = y, ref, 3, top + .25, kick, _blocks(y)
    full = _evidence(*args)
    sparse = _evidence(*args, cols, y.take(cols, axis=1))
    for original, compact in zip(full, sparse, strict=True):
        assert original[:, required].any()
        assert np.array_equal(original[:, required], compact[:, required[cols]])
