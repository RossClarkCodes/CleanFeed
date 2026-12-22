"""Parallel reference search preserves profile order and frame boundaries."""

from threading import Event

import numpy as np
import pytest

from cleanfeed.ice import IceCleaner

from .test_ice import _rink, _sample


def test_simultaneous_overlapping_references_match_single_tracker():
    single = IceCleaner([_sample()])
    duplicate = IceCleaner([_sample()] * 6)
    for i in range(8):
        frame, g = _rink(2 * i)
        original = frame.copy()
        expected = single.update(frame, g, 640)
        actual = duplicate.update(frame, g, 640)
        assert len(actual) == len(expected) == 1
        for before, after in zip(expected[0], actual[0], strict=True):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(frame, original)
    duplicate.reset()
    assert all(t.matrix is None and t.fade == 0 for t in duplicate.targets)


def test_slow_first_reference_keeps_first_place(monkeypatch):
    cleaner = IceCleaner([_sample()] * 6)
    released = Event()

    def track(index):
        def predict(*args):
            if index == 0:
                assert released.wait(3)
            if index == 2:
                released.set()
            return index
        return predict

    for i, target in enumerate(cleaner.targets):
        monkeypatch.setattr(target, "track", track(i))
        monkeypatch.setattr(target, "patch", lambda f, index, *args: index)
    assert cleaner._measure(None, None, None, None, 0, None, 1, ()) == list(range(6))


def test_worker_exception_returns_only_after_other_searches_finish(monkeypatch):
    cleaner = IceCleaner([_sample()] * 6)
    release, finished = Event(), Event()

    def bad(*args):
        release.set()
        raise ValueError("bad reference")

    def waiting(*args):
        assert release.wait(3)
        finished.set()

    monkeypatch.setattr(cleaner.targets[0], "track", bad)
    monkeypatch.setattr(cleaner.targets[1], "track", waiting)
    for t in cleaner.targets[2:]:
        monkeypatch.setattr(t, "track", lambda *args: None)
    with pytest.raises(ValueError, match="bad reference"):
        cleaner._measure(None, None, None, None, 0, None, 1, ())
    assert finished.is_set()
