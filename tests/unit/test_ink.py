"""Keep play ahead of the exposed-board classifier, even when the model votes clear."""

import cv2
import numpy as np
import pytest

from cleanfeed import ink


def _panel():
    context = np.full((80, 640, 3), 230, np.uint8)
    context[:16] = 88
    context[48:55] = (22, 196, 225)
    context[21:42, 170:315] = (204, 104, 60)   # bright blue print
    context[21:42, 374:510] = 44               # dark print
    context[31:34, 409:421] = 34               # faint puck on dark print
    context[31:34, 56:68] = 24                 # isolated puck
    gray = cv2.cvtColor(context[16:48], cv2.COLOR_BGR2GRAY)
    score = np.full(gray.shape, -5, np.float32)
    return context, score, np.zeros(640, bool), (gray < 154).astype(np.uint8), gray


def test_packaged_classifier_clears_dense_print_but_keeps_both_pucks():
    context, score, occ, mask, gray = _panel()
    # The model votes clear even on the two pucks. Their safeguards must
    # work independently of the model and without a previous frame.
    assert ink.exposed(context, score, occ, 45)[[62, 226, 415]].all()
    kept = ink.filter_print(context, score, occ, 45, mask, gray, None)
    assert not kept[9:22, 184:300].any()
    assert kept[15:18, 409:421].all()
    assert kept[15:18, 56:68].all()


def test_motion_protects_a_neighbourhood_within_dense_print():
    context, score, occ, mask, gray = _panel()
    motion = np.zeros_like(mask)
    motion[16, 220] = 1
    kept = ink.filter_print(context, score, occ, 45, mask, gray, motion)
    assert kept[14:19, 217:224].all()
    assert not kept[16, 254]


def test_occluded_kickplate_overrides_confident_clear_prediction(monkeypatch):
    context, score, occ, mask, gray = _panel()
    monkeypatch.setattr(ink, "logits", lambda features: np.full(len(features), -25.))
    occ[230] = True
    kept = ink.filter_print(context, score, occ, 45, mask, gray, None)
    assert kept[5:26, 220:241].all()
    assert not kept[16, 181]


@pytest.mark.parametrize("height", [26, 112])
def test_unresolved_or_closeup_board_keeps_original_mask(height):
    context, score, occ, mask, gray = _panel()
    expected = mask.copy()
    kept = ink.filter_print(context, score, occ, height, mask, gray, None)
    np.testing.assert_array_equal(kept, expected)
