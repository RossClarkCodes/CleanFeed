"""Only projected pale ink may extend the text matte."""
import cv2
import numpy as np

from cleanfeed.ice import IceCleaner
from cleanfeed.oval import add_oval


def _scene():
    a = np.full((36, 82, 3), 226, np.uint8)
    cv2.ellipse(a, (22, 24), (13, 4), 0, 0, 360, (149, 187, 151), -1)
    return a


def _paint(a, *, on_ice=True, dx=0):
    mat = np.float32([[1, 0, 19 + dx], [0, 1, 0]])
    alpha = np.zeros(a.shape[:2], np.uint8)
    limit = np.full_like(a, 172)
    add_oval(a, mat, 0, 0, alpha, limit, np.full_like(alpha, on_ice, dtype=bool))
    return alpha


def test_oval_survives_foreground_protection():
    a = _scene()
    a[:, 23:25] = 20
    mask = _paint(a)
    assert mask[24, 16] and mask[24, 30]
    assert not mask[:, 22:26].any()
    assert not _paint(a, on_ice=False).any()
    assert not _paint(a, dx=40).any()


def test_unrelated_text_does_not_enable_oval(tmp_path):
    tile = np.full((30, 62, 3), 222, np.uint8)
    cv2.putText(tile, "BTN", (3, 22), 0, .8, (110, 112, 111), 2)
    path = tmp_path / "paired.npz"
    np.savez(path, unmarked=tile, approved_green_oval=tile, bad_green_oval=tile[:, :61])
    assert [t.oval for t in IceCleaner.load(path).targets] == [False, True, False]


def test_jersey_green_and_pale_sleeve():
    a = _scene()
    a[17:31, 7:38] = (46, 132, 59)
    assert not _paint(a).any()
    a[:, 7:38] = (147, 189, 150)
    assert not _paint(a).any()
