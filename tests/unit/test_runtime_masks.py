"""Shortcuts must make the same decisions as the full-width mask rules."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from cleanfeed import ink
from cleanfeed.consensus import _Columns
from cleanfeed.foreground import kickplate_occlusion
from cleanfeed.geometry import YELLOW_HI, YELLOW_LO, BoardGeometry
from cleanfeed.guard import _component_mask


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_colour_vote_including_ties_and_global_offset(count):
    rng = np.random.default_rng(23)
    width = 180
    frame = rng.integers(0, 256, (64, 220, 3), np.uint8)
    top = np.full(width, 30.)
    g = BoardGeometry(10, 190, top, top + 24, top - 20, np.ones(width, bool), 1.)
    y = np.rint(30 + 24 * np.linspace(.3, .7, count)).astype(int)
    frame[y[: (count + 1) // 2], 10:80] = (2, 180, 227)
    hsv = cv2.cvtColor(frame[y, 10:190], cv2.COLOR_BGR2HSV)
    yellow = np.all((hsv >= YELLOW_LO) & (hsv <= YELLOW_HI), axis=2)
    expected = (~yellow).sum(axis=0) >= (count + 1) // 2
    np.testing.assert_array_equal(kickplate_occlusion(frame, g, count), expected)


def test_component_lookup_avoids_truncating_large_labels():
    rng = np.random.default_rng(143)
    for n in (2, 256, 257, 740):
        labels = rng.integers(0, n, (32, 640), np.int32)
        for flags in (np.arange(n) % 3 == 0, (np.arange(n) % 5).astype(np.uint8)):
            result = _component_mask(flags, labels)
            np.testing.assert_array_equal(result, flags[labels], strict=True)


@pytest.mark.parametrize("height", [31., 48., 87., 105.])
def test_sparse_classifier_matches_full_with_separate_islands(height):
    rng = np.random.default_rng(551)
    width = 1280
    for _ in range(6):
        context = rng.integers(0, 256, (80, width, 3), np.uint8).astype(np.float32)
        score = rng.uniform(-8, 2, (32, width)).astype(np.float32)
        occ = np.zeros(width, bool)
        occ[150:156] = True
        candidates = np.zeros(width, bool)
        candidates[[0, 3, 142, 510, 825, 853, width - 1]] = True
        actual = ink._exposed_candidates(context, score, occ, height, candidates)
        expected = ink.exposed(context, score, occ, height)
        np.testing.assert_array_equal(actual[candidates], expected[candidates])


def test_sparse_classifier_near_threshold_switches_to_full_width(monkeypatch):
    widths = []

    def infer(x, reference=False):
        widths.append(len(x))
        return np.full(len(x), -5.0001)

    monkeypatch.setattr(ink, "_infer", infer)
    context = np.zeros((80, 640, 3), np.float32)
    score = np.zeros((32, 640), np.float32)
    occ = np.zeros(640, bool)
    required = np.zeros_like(occ)
    required[310] = True
    assert ink._exposed_candidates(context, score, occ, 54., required)[310]
    assert widths[0] < 640
    assert widths[1:] == [640, 640]


def test_reused_column_map_pads_older_evidence_after_pan():
    coords = np.arange(17) + 2
    columns = _Columns(coords, 4, 20)
    history = np.ones((4, 13), np.uint8)
    expected = np.zeros((4, 17), np.uint8)
    expected[:, :11] = 1
    np.testing.assert_array_equal(columns.sample(history), expected)
