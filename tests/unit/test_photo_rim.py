"""Warm print borders should not be mistaken for white equipment."""

import numpy as np

from cleanfeed.photograph import protect_photo


def test_orange_rim_requires_dense_type_and_clear_margin():
    context = np.full((80, 640, 3), 196, np.uint8)
    strip = context[16:48]
    strip[:, ::2] = (32, 80, 182)
    strip[:, 80:240] = (60, 77, 127)
    strip[::2, 80:240] = (98, 135, 171)
    strip[:, 325:328] = 41
    context[59:, 394:398] = (32, 80, 182)
    occ = np.zeros(640, bool)
    protected = np.zeros((32, 640), bool)
    protected[7:14, 480:503] = True
    clean = protect_photo(strip, np.ones_like(protected), occ, context, protected)
    assert not clean[10, 306]
    assert clean[10, 324] and clean[10, 328]
    assert clean[10, 396]
    assert clean[protected].all()
