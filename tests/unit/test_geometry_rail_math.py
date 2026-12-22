"""Coordinate, numerical and label-range contracts for the real-time board detector."""

import cv2
import numpy as np
import pytest

from cleanfeed import geometry


@pytest.mark.parametrize("n", [64, 157, 640])
@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_regular_grid_fit_agrees_with_reweighted_polyfit(n, degree):
    x = np.arange(n, dtype=float)
    values = 5 + .007 * x + np.sin(x / 10) + 2 * (x % 9 == 0)
    evidence = x % 13 != 1
    xn = (x - x.mean()) / x.std()
    weights = evidence.astype(float)
    for _ in range(4):
        expected = np.polyval(np.polyfit(xn, values, degree, w=np.sqrt(weights)), xn)
        residual = np.abs(values - expected)
        k = 1.5 * (1.4826 * np.median(residual[evidence]) + 1e-6)
        weights = evidence * np.minimum(1., k / np.maximum(residual, 1e-12))

    grid, basis = geometry._column_basis(n, degree)
    assert not grid.flags.writeable and not basis.flags.writeable
    actual = geometry._reweight(grid, basis, values, 4, evidence)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(actual, geometry.robust_polyfit(x, values, degree, w0=evidence))


@pytest.mark.parametrize(("height", "width"), [(360, 640), (481, 853)])
def test_compact_labels_preserve_priorities_and_extreme_rows(monkeypatch, height, width):
    # Isolated yellow flecks extend the labelled rectangle to its worst-case height.
    image = np.full((height, width, 3), 55, np.uint8)
    y = height // 3
    image[y-22:] = 226
    image[y:y+5] = (15, 173, 222)
    image[y:y+5, width//2-9:width//2+9] = 32
    image[[0, -1], 0] = (15, 173, 222)
    result = geometry.detect_kickplate(image)
    assert result is not None
    original = cv2.connectedComponentsWithStats

    def wide(*args, **kwargs):
        kwargs["ltype"] = cv2.CV_32S
        return original(*args, **kwargs)

    monkeypatch.setattr(cv2, "connectedComponentsWithStats", wide)
    expected = geometry.detect_kickplate(image)
    for field in ("x0", "x1", "top", "bottom", "evidence"):
        np.testing.assert_array_equal(result[field], expected[field])


@pytest.mark.parametrize("size", [7, 11, 19, 89])
def test_sliding_median_preserves_edges_and_input(size):
    values = np.cos(np.arange(210) * 2.7)[::-1]
    saved = values.copy()
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(values, size // 2, mode="edge"), size)
    np.testing.assert_array_equal(geometry._median1d(values, size), np.median(windows, axis=1))
    np.testing.assert_array_equal(values, saved)
