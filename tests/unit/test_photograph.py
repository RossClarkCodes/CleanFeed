"""Reject false rails and require a textured ad in the actual strip."""
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.photograph import bridge_photo, protect_photo


def sample():
    z = np.full((80, 640, 3), 196, np.uint8)
    strip = z[16:48]
    strip[:, ::2] = (32, 80, 182)
    strip[:, 80:240] = (60, 77, 127)
    strip[::2, 80:240] = (98, 135, 171)
    mask = np.ones((32, 640), bool)
    occ = np.zeros(640, bool)
    keep = np.zeros_like(mask)
    return strip, mask, occ, z, keep


def test_photo_requires_more_than_warm_letters():
    strip, mask, occ, context, protected = sample()
    strip[:, 80:240] = (40, 100, 203)
    strip[10:, 110:114] = (40, 80, 150)
    assert np.array_equal(protect_photo(strip, mask, occ, context, protected), mask)


def test_photo_keeps_gear_and_orange_uniform():
    strip, mask, occ, context, protected = sample()
    strip[:, 128:131] = 35
    strip[10:25, 150:165] = (180, 191, 183)
    context[26:70, 181:188] = (31, 78, 194)
    protected[6:17, 106:114] = True
    out = protect_photo(strip, mask, occ, context, protected)
    assert out[protected].all()
    assert out[:, 126:133].all()
    assert out[10:25, 150:165].all()
    assert out[10:, 181:188].all()
    assert not out[14, 216]


def test_bridge_only_paired_rail_excursion():
    y = np.linspace(180, 95, 640)
    step = y.copy()
    step[220:293] -= 33
    g = BoardGeometry(0, 640, step, step+5, step-32, np.ones(640, bool), .95)
    fixed = bridge_photo(g, 640)
    assert not fixed.evidence[245]
    np.testing.assert_allclose(fixed.kick_top, y)
    step[293:] -= 33
    assert bridge_photo(g, 640) is g
