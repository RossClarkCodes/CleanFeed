"""Frame scheduling logic of the app (pure, no Qt)."""

from __future__ import annotations

import time

import pytest

from cleanfeed.app.audio import WallClock
from cleanfeed.app.modes import Quality, pipeline_settings
from cleanfeed.app.scheduler import Frame, FrameScheduler, RollingWindow, should_skip_processing

DT = 1 / 60


def frames(n: int, start: int = 0) -> list[Frame]:
    return [Frame(i, i * DT) for i in range(start, start + n)]


def test_nothing_presented_before_due():
    s = FrameScheduler(DT)
    for f in frames(3, start=1):
        s.push(f)
    show, dropped = s.pick(clock=0.5 * DT)
    assert show is None and dropped == [] and len(s) == 3


def test_presents_each_frame_when_on_time():
    s = FrameScheduler(DT)
    for f in frames(5):
        s.push(f)
    shown = []
    for i in range(5):
        show, dropped = s.pick(clock=i * DT + 0.002)
        assert dropped == []
        shown.append(show.index)
    assert shown == [0, 1, 2, 3, 4] and s.dropped == 0


def test_late_frames_dropped_newest_due_shown():
    s = FrameScheduler(DT)
    for f in frames(6):
        s.push(f)
    # display stalled: clock is now past frames 0..3
    show, dropped = s.pick(clock=3 * DT + 0.001)
    assert show.index == 3
    assert [f.index for f in dropped] == [0, 1, 2]
    assert s.dropped == 3
    assert [f.index for f in s.queue] == [4, 5]       # future frames are kept


def test_frame_later_than_max_late_is_dropped_not_shown():
    s = FrameScheduler(DT, max_late=2 * DT)
    s.push(Frame(0, 0.0))
    show, dropped = s.pick(clock=3 * DT)               # 50 ms late > 33 ms tolerance
    assert show is None and len(dropped) == 1 and s.dropped == 1


def test_no_drift_under_slow_display():
    """Presenting only every 3rd tick must still track the clock (drops, never lags)."""
    s = FrameScheduler(DT)
    for f in frames(60):
        s.push(f)
    for k in range(1, 20):
        clock = 3 * k * DT + 0.001
        show, _ = s.pick(clock)
        assert show is not None and abs(show.pts - clock) < DT
    assert s.dropped == 3 + 2 * 18          # first pick drops 0..2, then two of every three


def test_skip_processing_rule():
    # frame due in 30 ms, processing takes 15 ms: process it
    assert not should_skip_processing(pts=1.030, clock=1.0, est_proc_s=0.015, max_late=0.004, playing=True)
    # frame due in 5 ms, processing takes 15 ms: it would be late, skip it
    assert should_skip_processing(pts=1.005, clock=1.0, est_proc_s=0.015, max_late=0.004, playing=True)
    # never skip while paused
    assert not should_skip_processing(pts=0.5, clock=1.0, est_proc_s=0.015, max_late=0.004, playing=False)


def test_rolling_window_p50_and_rate():
    w = RollingWindow(2.0)
    for i in range(121):
        w.add(i / 60, float(i % 10))
    assert w.rate(2.0) == pytest.approx(60, rel=0.02)
    assert w.percentile(2.0, 50) == pytest.approx(4.5, abs=0.6)
    assert w.values(10.0) == []                       # everything aged out


def test_quality_mapping_in_one_place():
    assert pipeline_settings(Quality.QUALITY)["det_width"] == 640
    assert pipeline_settings(Quality.PERFORMANCE)["det_width"] == 480


def test_wall_clock_pause_play():
    c = WallClock()
    c.start(2.0, playing=False)
    time.sleep(0.02)
    assert c.position() == 2.0
    c.play()
    time.sleep(0.03)
    p = c.position()
    assert 2.02 < p < 2.5
    c.pause()
    time.sleep(0.02)
    assert c.position() == pytest.approx(p, abs=0.005)
