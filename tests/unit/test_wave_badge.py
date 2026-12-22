"""A reversed-letter badge behind the net must not take a helmet with it."""

import numpy as np

from cleanfeed.wave_badge import clear_wave


def _scene():
    strip = np.full((32, 960, 3), 184, np.uint8)
    strip[4:28, 453:487] = 17
    for x in (456, 463, 469, 474, 481):
        strip[9:17, x : x + 3] = 165
    wave = (22 + np.rint(np.sin(np.arange(30) / 5))).astype(int)
    for x, y in enumerate(wave, 455):
        strip[y : y + 2, x] = 121
    mask = np.zeros(strip.shape[:2], bool)
    mask[16:32, 452:488] = True
    return strip, mask, np.zeros_like(mask), np.zeros(mask.shape, np.uint8)


def test_wave_badge_keeps_dark_helmet_and_motion_in_front():
    strip, mask, protected, moving = _scene()
    strip[21:, 465:473] = 22
    strip[18:22, 479:483] = (37, 46, 163)
    protected[17:23, 455:459] = True
    moving[21:24, 475:482] = 1
    before = mask.copy()
    result = clear_wave(strip, mask, protected, moving)
    assert np.count_nonzero(mask & ~result) > 100
    assert np.array_equal(mask, before)
    assert result[protected].all() and result[moving != 0].all()
    assert result[21:, 465:473].all()
    assert result[18:22, 479:483].all()


def test_wave_badge_requires_the_light_stroke_and_exposed_outside_margin():
    strip, mask, protected, _ = _scene()
    assert np.count_nonzero(mask & ~clear_wave(strip, mask, protected, None)) > 210
    strip[20:28, 453:487] = 17
    assert np.array_equal(clear_wave(strip, mask, protected, None), mask)
    strip, mask, protected, _ = _scene()
    strip[:, 442:453] = strip[:, 487:498] = 69
    assert np.array_equal(clear_wave(strip, mask, protected, None), mask)


def test_wave_badge_rejects_an_unlettered_block_and_all_protected_pixels():
    strip, mask, protected, _ = _scene()
    assert np.array_equal(clear_wave(strip, mask, mask.copy(), None), mask)
    strip[9:17, 453:487] = 17
    assert np.array_equal(clear_wave(strip, mask, protected, None), mask)
