"""The upper yellow cap and the lower yellow rail can split at a blue line."""

import numpy as np

from cleanfeed.geometry import BoardGeometry, detect_board
from cleanfeed.pipeline import _cap_jump, _retry_plate


def _case():
    frame = np.full((360, 640, 3), 63, np.uint8)
    frame[81:84] = (10, 160, 213)
    frame[84:105] = 201
    frame[105:110] = (9, 160, 215)
    frame[110:] = 225
    frame[84:110, 310:318] = (171, 49, 32)
    prev = detect_board(frame)
    assert prev is not None
    jump = np.zeros(640)
    jump[317:] = -23.0
    wrong = BoardGeometry(0, 640, prev.kick_top + jump, prev.kick_bottom + jump, prev.board_top + jump, prev.evidence, 0.99)
    return frame, prev, wrong


def test_blue_line_split_needs_fresh_lower_rail_evidence():
    frame, prev, wrong = _case()
    assert _cap_jump(wrong, prev, 0.0, 0.0)
    recovered = _retry_plate(wrong, prev, frame, 640, 0.0, 0.0)
    assert np.max(abs(recovered.kick_top - prev.kick_top)) < 1.5
    frame[101:112] = 215
    assert _retry_plate(wrong, prev, frame, 640, 0.0, 0.0) is wrong


def test_full_camera_shift_and_small_obstructions_are_not_split_rails():
    frame, prev, wrong = _case()
    assert not _cap_jump(prev, prev, 0.0, 22.0)
    wrong.kick_top[332:] = prev.kick_top[332:]
    assert not _cap_jump(wrong, prev, 0.0, 0.0)
    assert _retry_plate(wrong, prev, frame, 640, 0.0, 0.0) is wrong


def test_shortened_board_reacquires_the_edge_only_with_fresh_yellow():
    frame, prev, _ = _case()
    start = 83
    partial = BoardGeometry(
        start, 640, prev.kick_top[start:], prev.kick_bottom[start:], prev.board_top[start:], prev.evidence[start:], 0.98
    )
    recovered = _retry_plate(partial, prev, frame, 640, 0.0, 0.0)
    assert recovered.x0 == 0 and recovered.x1 == 640
    frame[:111, :110] = 126
    assert _retry_plate(partial, prev, frame, 640, 0.0, 0.0) is partial
