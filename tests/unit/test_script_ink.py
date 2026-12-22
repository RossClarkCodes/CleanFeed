"""Checks for script misclassified as foreground when a net overlaps the ad."""
import cv2
import numpy as np

from cleanfeed.script_ink import clear_script


def _scene():
    strip = np.full((32, 1280, 3), 190, np.uint8)
    cv2.putText(strip, "SPORTS!", (424, 26), cv2.FONT_HERSHEY_DUPLEX, 1.1, (51, 30, 100), 3)
    mask = np.zeros(strip.shape[:2], bool)
    mask[:, 478:516] = True
    return strip, mask, np.zeros_like(mask)


def test_script_on_white_with_puck_and_raised_shaft():
    strip, mask, protected = _scene()
    strip[16:19, 488:495] = 12
    strip[:, 505:508] = 46
    protected[11:20, 479:487] = True
    before = mask.copy()
    out = clear_script(strip, mask, protected)
    assert np.count_nonzero(mask & ~out) > 70
    assert out[16:19, 488:495].all() and out[:, 505:508].all()
    assert out[protected].all()
    assert np.array_equal(before, mask)


def test_no_override_of_net_post_or_covered_uniform():
    strip, mask, protected = _scene()
    strip[:, 490:501] = (46, 28, 105)
    out = clear_script(strip, mask, protected)
    assert out[:, 490:501].all()
    mask[:] = True
    assert clear_script(strip, mask, protected).all()


def test_ink_needs_white_board_and_matching_exposed_strokes():
    strip, mask, protected = _scene()
    strip[strip[:, :, 1] > 155] = 84
    assert np.array_equal(mask, clear_script(strip, mask, protected))
    strip[:] = 190
    strip[:, 490:501] = (46, 28, 105)
    assert np.array_equal(mask, clear_script(strip, mask, protected))


def test_exposed_letter_inside_wide_crossing_region():
    strip, mask, protected = _scene()
    score = np.ones(mask.shape, np.float32)
    protected[:] = mask
    moving = np.zeros_like(mask)
    out = clear_script(strip, mask, protected, score, moving)
    assert np.count_nonzero(mask & ~out) > 70
    assert np.array_equal(mask, clear_script(strip, mask, protected, score, mask))
    assert np.array_equal(mask, clear_script(strip, mask, protected, score * 5, moving))


def test_print_above_short_post_and_referee_trim():
    strip, mask, protected = _scene()
    strip[6:10, 485:493] = (51, 30, 100)
    strip[26:, 485:493] = (51, 30, 100)
    strip[12:15, 494:514] = (26, 56, 174)
    score = np.ones(mask.shape, np.float32)
    out = clear_script(strip, mask, protected, score, np.zeros_like(mask))
    assert not out[7:9, 485:493].any()
    assert out[26:, 485:493].all()
    assert out[12:15, 494:514].all()

def test_red_armband_next_to_ad():
    strip, mask, protected = _scene()
    strip[4:23, 496:515] = (48, 46, 46)
    strip[9:14, 484:496] = (85, 78, 151)
    score = np.ones(mask.shape, np.float32)
    score[4:23, 496:515] = 6.
    out = clear_script(strip, mask, protected, score, np.zeros_like(mask))
    assert out[9:14, 484:496].all()
