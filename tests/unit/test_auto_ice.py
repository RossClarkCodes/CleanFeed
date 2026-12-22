"""Discovery is opt-in and requires independent evidence across a moving shot."""

import cv2
import pytest

from cleanfeed import cli
from cleanfeed.auto_ice import AutoIce
from cleanfeed.ice import IceCleaner

from .test_ice import _rink, _sample


def _observe(cleaner, offset, boxes=(), occlude=False):
    # Start clear of the red faceoff dot at x=125.
    offset += 16
    frame, geometry = _rink(offset)
    if occlude:
        cv2.rectangle(frame, (160 + offset, 108), (173 + offset, 164), (26, 35, 48), -1)
    return cleaner.update(frame, geometry, 640, boxes)


def test_consensus_only_after_three_moving_samples():
    cleaner = AutoIce()
    for n in range(16):
        assert not _observe(cleaner, n * 2)
    assert _observe(cleaner, 32)
    cleaner.reset()
    assert _observe(cleaner, 32)
    assert not _observe(AutoIce(), 32)


def test_no_stationary_lock_or_votes_across_cuts():
    cleaner = AutoIce()
    for _ in range(24):
        assert not _observe(cleaner, 0)
    cleaner.reset()
    assert not _observe(cleaner, 40)


def test_never_learn_under_overlay_or_player():
    for occluded in (False, True):
        cleaner = AutoIce()
        for n in range(32):
            assert not _observe(cleaner, n * 2, () if occluded else [(130, 100, 290, 170)], occluded)


def test_cli_discovery_only_when_requested_and_unregistered(monkeypatch):
    monkeypatch.setattr(cli, "cmd_process", lambda args: cli._build_pipeline(args, device="cpu"))
    monkeypatch.setattr(cli, "load_registered", lambda path: None)
    args = ["process", "unused.mp4", "-o", "unused-output.mp4"]
    assert cli.main(args).ice is None
    assert isinstance(cli.main([*args, "--auto-ice"]).ice, AutoIce)
    registered = IceCleaner([_sample()])
    monkeypatch.setattr(cli, "load_registered", lambda path: registered)
    assert cli.main([*args, "--auto-ice"]).ice is registered
    assert cli.main([*args, "--no-ice"]).ice is None
    with pytest.raises(SystemExit):
        cli.main([*args, "--auto-ice", "--ice-profile", "unused.npz"])
