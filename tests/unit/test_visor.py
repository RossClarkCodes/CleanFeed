"""Keep small enclosed gaps on a player's face separate from ad strokes."""
import numpy as np

from cleanfeed.visor import seal_visor


def test_face_pinhole():
    strip = np.full((32, 400, 3), 185, dtype=np.uint8)
    strip[3:16, 186:212] = (76, 71, 100)
    mask = np.zeros(strip.shape[:2], bool)
    mask[3:16, 186:212] = True
    mask[9, 194:198] = False
    score = np.full(mask.shape, 4.8, np.float32)
    out = seal_visor(strip, mask, score)
    assert out[9, 194:198].all()
    assert not mask[9, 194:198].any()
    assert np.count_nonzero(out != mask) == 4
    assert np.array_equal(mask, seal_visor(strip, mask, score * .5))


def test_visor_skips_ink_and_open_space():
    strip = np.full((32, 400, 3), 185, dtype=np.uint8)
    strip[9, 194:198] = (76, 71, 100)
    mask = np.zeros(strip.shape[:2], bool)
    mask[3:16, 186:212] = True
    mask[9, 194:198] = False
    score = np.full(mask.shape, 6, np.float32)
    assert np.array_equal(mask, seal_visor(strip, mask, score))
    strip[3:16, 186:212] = (76, 71, 100)
    mask[8:12, 193:200] = False
    assert np.array_equal(mask, seal_visor(strip, mask, score))

