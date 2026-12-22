"""A goal frame under an orange ad is distinct from an orange sleeve."""
import numpy as np

from cleanfeed.photograph import protect_photo


def _scene():
    context = np.full((80, 640, 3), 197, np.uint8)
    strip = context[16:48]
    strip[2:30, ::2] = (32, 80, 182)
    strip[:, 80:240] = (60, 77, 127)
    strip[::2, 80:240] = (98, 135, 171)
    strip[6:26, 302:350] = (32, 80, 182)
    context[60:76, 300:354] = (107, 104, 183)
    occ = np.zeros(640, bool)
    occ[300:354] = True
    mask = np.ones((32, 640), bool)
    protected = np.zeros_like(mask)
    return strip, mask, occ, context, protected


def test_red_frame_below_orange_type_with_moving_stick_and_dark_puck():
    strip, mask, occ, context, protected = _scene()
    mask[6:9, 302:330] = False
    strip[10:13, 310:316] = 23
    strip[:, 337:340] = 41
    protected[9:14, 331:334] = True
    moving = np.zeros_like(mask)
    moving[13:17, 318:322] = True
    out = protect_photo(strip, mask, occ, context, protected, moving)
    assert not out[15, 325]
    assert out[protected | moving].all()
    assert out[9:14, 309:317].all()
    assert out[5:28, 336:341].all()
    assert out[-2:, occ].all()


def test_amber_uniform_below_kickplate_keeps_its_upper_coverage():
    strip, mask, occ, context, protected = _scene()
    context[67:76, 321:330] = (30, 75, 174)
    out = protect_photo(strip, mask, occ, context, protected)
    assert out[6:26, 302:350].all()


def test_isolated_orange_equipment_without_exposed_lettering_is_retained():
    strip, mask, occ, context, protected = _scene()
    protected[:, 260:396] = True
    protected[7:23, 308:346] = False
    out = protect_photo(strip, mask, occ, context, protected)
    assert out[7:23, 308:346].all()
