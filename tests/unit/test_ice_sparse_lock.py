"""Additional registration attempts never bypass foreground and ink checks."""
import cv2
import numpy as np

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner


def _fixture():
    tile = np.full((60, 128, 3), 222, np.uint8)
    cv2.putText(tile, "RINK", (12, 21), 0, .81, (119, 122, 122), 2, cv2.LINE_AA)
    tile = cv2.warpAffine(tile, np.float32([[1, 0, 0], [.32, 1, 0]]), (128, 60), borderValue=(222,) * 3)
    frame = np.full((360, 640, 3), 222, np.uint8)
    frame[132:192, 324:452] = tile
    y = np.full(640, 85.)
    board = BoardGeometry(0, 640, y - 4, y, y - 27, np.ones(640, bool), 1.)
    return IceCleaner([tile]), frame, board


def test_sparse_registration_survives_loss_of_thumbnail(monkeypatch):
    cleaner, frame, board = _fixture()
    target = cleaner.targets[0]
    assert target.support and target.neutral
    monkeypatch.setattr(target, "_find", lambda *_: None)
    assert cleaner.update(frame, board, 640)
    assert target.confidence >= .70
    assert np.allclose(target.matrix[:, 2], [324., 132.], atol=.5)


def test_weak_peak_still_needs_flow_confirmation(monkeypatch):
    cleaner, frame, board = _fixture()
    target = cleaner.targets[0]
    attempts = []

    def no_match(gray, guess):
        attempts.append(guess)
        return None

    monkeypatch.setattr(target, "_align", no_match)
    monkeypatch.setattr(target, "_find", lambda *_: None)
    assert not cleaner.update(frame, board, 640)
    assert attempts
    assert target.age == 0
    assert target.matrix is None
