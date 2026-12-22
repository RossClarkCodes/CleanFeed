"""A sponsor seen at a cut needs a full uninterrupted track to skip the fade."""

import numpy as np

from cleanfeed.glass import GlassTracker, panel_patch
from cleanfeed.glass_start import GlassStart

from .test_glass import _scene


def _run(n, cut=None):
    lead = GlassStart()
    tracker = GlassTracker()
    boxes = [(0, 0, 640, 87)]
    out = []
    for j in range(n):
        if j == cut:
            tracker.reset()
        small, g = _scene(j)
        tracks = tracker.update(small, g, 640, 1, 0)
        data = {"patches": [panel_patch(small, t, 1., boxes) for t in tracks], "fg_strip": True}
        out.append(data["patches"])
        lead.observe((data, 1., j == cut), tracker, small, boxes, 640)
    return out


def test_export_confirms_glass_at_opening_without_covering_clock():
    for patches in _run(12):
        assert len(patches) == 1
        _, y, _, a = patches[0]
        assert a.max() == 1
        assert not np.any(a[:max(0, 87 - y)])


def test_short_window_and_cut_keep_normal_confirmation():
    for patches in [_run(9), _run(12, cut=6)]:
        assert not any(patches[:2])
        assert patches[2][0][3].max() == .125
        if len(patches) == 12:
            assert not any(patches[6:8])
