"""The short-run warp must preserve signed coordinates and padding."""
import cv2
import numpy as np

from cleanfeed.consensus import _Columns


def test_column_maps():
    rng = np.random.default_rng(513)
    for width in (1, 16, 257, 1280):
        h = 32
        image = rng.integers(0, 256, (h, width, 3), np.uint8)
        mask = rng.integers(0, 2, (h, width), np.uint8)
        for length in (1, width, width + 11):
            x = np.arange(length)
            for coords in (x, x - 4, x + 7, x + (x // 22), x - (x // 9), x[::-1], x - 10000,
                           rng.integers(-10, width + 10, length)):
                grid = np.empty((h, length, 2), np.int16)
                grid[..., 0] = coords
                grid[..., 1] = np.arange(h)[:, None]
                warper = _Columns(coords, h, width)
                for data, fill in ((image, 255), (image, 0), (mask, 0)):
                    expected = cv2.remap(data, grid, None, cv2.INTER_NEAREST, borderValue=(fill,) * 3)
                    np.testing.assert_array_equal(warper.sample(data, fill), expected)
