"""Validate export strength when a wider sample wins an overlap tie."""
from types import SimpleNamespace

import numpy as np

from cleanfeed.ice_window import IceWindow, _Hit


class _Print:
    neutral = True
    near = None


def _switch(offset=0, count=10, neutral=True, cut=False, backfill=False):
    owners = (_Print(), _Print())
    owners[1].neutral = neutral
    window = IceWindow()
    pictures = []
    for i in range(12 + count):
        incoming = int(i >= 12)
        width = 76 if incoming else 62
        left = 150 + 2 * i
        mask = np.zeros((18, width), np.uint8)
        x = 4 + incoming * offset
        mask[4:12, x:x+30] = 255
        patch = ((left, 100, left + 2 * width, 136), None, mask)
        fade = min(8, i - 11) if incoming else 8
        hit = _Hit(patch, np.eye(2, 3), 0 if backfill and 12 <= i < 15 else fade)
        data = {"ice": []}
        f = SimpleNamespace(hits={owners[incoming]: hit}, data=data, cut=cut and i == 12, scale=2.)
        pictures.append(data)
        window.pending.append(f)
    while window.pending:
        window.finish()
    return [int(d["ice"][0][2].max()) if d["ice"] else 0 for d in pictures]


def test_same_neutral_print_stays_opaque_across_a_crop_change():
    assert _switch() == [255] * 22
    assert _switch(backfill=True) == [255] * 22


def test_different_masks_or_a_colour_change_do_not_transfer_opacity():
    for strength in (_switch(offset=40), _switch(neutral=False)):
        assert strength[11:13] == [32, 32]


def test_short_lock_and_camera_cut_keep_their_own_timing():
    assert _switch(count=2)[11:13] == [32, 32]
    assert _switch(offset=40, cut=True)[11:13] == [255, 255]

