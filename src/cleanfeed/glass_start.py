"""Confirm a panel already visible on the opening picture of a shot."""

from dataclasses import replace

import numpy as np

from .glass import panel_patch


class GlassStart:
    """Finish the initial fade before playback only for uninterrupted locks.

    The export queue holds the actual pictures. Keep the first two unconfirmed
    patches separately and cache just the fade masks of the next seven.
    """

    def __init__(self):
        self.first = True
        self.candidates = {}
        self.age = 0

    def observe(self, analysis, glass, small, boxes, width):
        data, _, cut = analysis
        if cut or self.first:
            self.candidates = {id(t): (t, [], []) for t in glass.tracks if t.age == 1}
            self.age = 0
            self.first = False
        if not self.candidates:
            return
        if data is None or data["fg_strip"] is None:
            self.candidates.clear()
            return
        self.age += 1
        keep = {}
        for t in glass.tracks:
            candidate = self.candidates.get(id(t))
            if candidate is None or t.gaps or t.age != self.age:
                continue
            _, early, masks = candidate
            if self.age <= 2:
                # A separate sampler cannot affect the live texture estimate.
                patch = panel_patch(small, replace(t, age=10), width / small.shape[1], boxes)
                if patch is None:
                    continue
                early.append((data, patch))
            else:
                if t.open_alpha is None or not any(p[3] is t.open_alpha for p in data["patches"]):
                    continue
                if self.age == 10:
                    for frame, patch in early:
                        frame["patches"].append(patch)
                    for age, mask in masks:
                        np.minimum(mask * (8 / (age - 2)), 1., out=mask)
                    continue
                masks.append((self.age, t.open_alpha))
            keep[id(t)] = candidate
        self.candidates = keep
