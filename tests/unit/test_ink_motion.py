"""Stationary type can animate in several places at once."""

import numpy as np

from cleanfeed.guard import _ignore_synchronised_print


def test_ignore_only_distant_matching_ink_and_keep_equipment():
    strip = np.full((32, 1000, 3), 205, np.float32)
    score = np.full((32, 1000), -6., np.float32)
    changes = np.zeros((32, 1000), np.uint8)
    occ = np.zeros(1000, bool)
    strip[12:17, 140:156] = (160, 87, 50)
    changes[12:17, 140:156] = 1
    local = changes.copy()
    _ignore_synchronised_print(changes, strip, score, occ)
    np.testing.assert_array_equal(changes, local)
    # A second distant blue mark appears along with a dark moving puck,
    # a foreground prediction and an occluded patch of identical colour.
    strip[12:17, 710:785] = (160, 87, 50)
    changes[12:17, 710:785] = 1
    strip[14:16, 717:726] = (25, 26, 24)
    score[12:17, 740:750] = 2
    occ[770:785] = True
    _ignore_synchronised_print(changes, strip, score, occ)
    assert not changes[:, 140:156].any()
    assert not changes[:, 730:740].any()
    assert changes[14:16, 717:726].all()
    assert changes[12:17, 740:750].all()
    assert changes[12:17, 770:785].all()
