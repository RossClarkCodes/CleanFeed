"""Numerical and coordinate contracts for the reduced-work geometry path."""

import numpy as np
import pytest

from cleanfeed.geometry import detect_board, robust_polyfit


@pytest.mark.parametrize("kick", [27, 104, 137])
def test_cropped_label_and_rail_rows_keep_image_coordinates(kick):
    # First yellow row can be odd. Include two components of identical width,
    # an obscured gap and an independently translated top edge.
    frame = np.full((160, 320, 3), 57, np.uint8)
    frame[kick - 16:kick] = 215
    frame[kick:kick + 4] = (11, 182, 219)
    frame[kick + 4:] = 232
    frame[:, 154:166] = 38
    g = detect_board(frame, det_width=320)
    assert g is not None
    assert (g.x0, g.x1) == (0, 320)
    np.testing.assert_allclose(g.kick_top, kick - .5, atol=1e-8)
    np.testing.assert_allclose(g.kick_bottom, kick + 3.5, atol=1e-8)
    assert np.max(abs(g.board_top - (kick - 16))) < 1.
    assert not g.evidence[154:166].any()
    assert g.evidence.sum() == 308


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_reused_polynomial_basis_matches_weighted_fit(degree):
    x = np.arange(183, dtype=np.float64)
    y = 8 + x * .04 + np.cos(x / 13)
    evidence = (x % 7 != 4).astype(float)
    y[evidence == 0] = -116
    ref = np.polyval(np.polyfit(x, y, degree, w=evidence), x)
    fitted = robust_polyfit(x, y, degree, iters=1, w0=evidence)
    np.testing.assert_allclose(fitted, ref, atol=1e-10, rtol=0)
    fallback = robust_polyfit(x, y, degree, w0=np.zeros_like(x))
    np.testing.assert_array_equal(fallback, np.full_like(y, np.median(y)))
