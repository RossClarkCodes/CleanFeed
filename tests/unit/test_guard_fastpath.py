"""Behavioral checks for skipping redundant processing on CPU and GPU-fed strips."""

import numpy as np
import pytest

from cleanfeed import ink
from cleanfeed.frames import CpuFrame
from cleanfeed.geometry import BoardGeometry
from cleanfeed.guard import ForegroundGuard


@pytest.mark.parametrize("blocked", [False, True])
def test_sparse_kick_lookup_preserves_absolute_coordinates(monkeypatch, blocked):
    # Two identical paint samples. One may continue through an occluded kickplate.
    width, start = 160, 28
    strip = np.full((32, width, 3), 222, np.float32)
    strip[:, [31, 84]] = (181, 105, 85)
    score = np.full(strip.shape[:2], -9, np.float32)
    guard = ForegroundGuard()
    monkeypatch.setattr(guard, "_predict", lambda *_: (strip, score))
    frame = CpuFrame(np.full((100, 230, 3), 222, np.uint8))
    frame.bgr[70:77, start + 84] = (181, 105, 85)
    recorded = []
    original = frame.sample_points

    def read(y, x):
        recorded.extend(x.ravel())
        return original(y, x)

    monkeypatch.setattr(frame, "sample_points", read)
    geom = BoardGeometry(start, start + width, np.full(width, 70.), np.full(width, 76.),
                         np.full(width, 30.), np.ones(width, bool), 1.)
    occ = np.zeros(width, bool)
    occ[84] = blocked
    _, mask = guard.update(frame, geom, 0., occ)
    assert recorded == ([start + 84] if blocked else [])
    assert mask[:, 84].all() == blocked
    assert not mask[:, 31].any()


def test_borderline_decision_uses_original_arithmetic(monkeypatch):
    def infer(x, reference=False):
        return np.full(len(x), -5.0001 if reference else -4.9999)

    monkeypatch.setattr(ink, "_infer", infer)
    assert (ink.logits(np.zeros((640, 81), np.float32)) < -5).all()


def test_no_classifier_needed_for_protected_dark_panel(monkeypatch):
    def unexpected(*_):
        pytest.fail("The entire mask is protected")

    monkeypatch.setattr(ink, "exposed", unexpected)
    gray = np.full((32, 640), 85., np.float32)
    mask = np.ones_like(gray, dtype=np.uint8)
    result = ink.filter_print(None, None, None, 44, mask, gray, None)
    assert result.all()
