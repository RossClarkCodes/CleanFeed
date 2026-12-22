"""Two shots mixed together. Boards of one must not be painted over people of the other."""
import cv2
import numpy as np
import pytest

from cleanfeed.pipeline import build_default
from cleanfeed.shots import ShotTracker
from cleanfeed_eval.synth import SyntheticBroadcast

SIZE, START, LENGTH = (480, 270), 10, 14


def _shot(scenario, seed):
    """The opening shot only. The close-up scenario cuts between several."""
    frames = SyntheticBroadcast(scenario, SIZE, 8 * (START + LENGTH), seed)
    return [f.frame_ads for f, _ in zip(frames, range(START + LENGTH), strict=False) if f.shot_id == 0]


def _dissolve(first, second):
    """Both pictures keep moving. Yields frame and the weight of the second shot."""
    n = START + LENGTH
    a, b = _shot(first, 31), _shot(second, 32)
    assert len(a) == len(b) == n
    for i in range(START + n):
        w = float(np.clip((i - START + 1) / (LENGTH + 1), 0, 1))
        if w == 0:
            yield a[i], w
        elif w == 1:
            yield b[i - START], w
        else:
            yield cv2.addWeighted(a[i], 1 - w, b[i - START], w, 0), w


@pytest.mark.parametrize("shots", [("board_battle", "closeup_only"), ("closeup_only", "board_battle")])
def test_dissolve_with_a_close_up_is_recognised_while_it_lasts(shots):
    tracker = ShotTracker()
    seen = []
    for frame, w in _dissolve(*shots):
        cut, _, _ = tracker.update(frame)
        seen.append((w, tracker.mixing or cut))
    inside = [hit for w, hit in seen if 0 < w < 1]
    # The first mixed picture has nothing to be compared with.
    assert all(inside[1:])
    assert not any(hit for w, hit in seen[2:START])


@pytest.mark.parametrize("scenario", ["fast_pan", "zoom", "slow_pan", "ad_rotation", "animated_ads"])
def test_camera_motion_and_changing_ads_are_not_a_dissolve(scenario):
    tracker = ShotTracker()
    for i, f in enumerate(SyntheticBroadcast(scenario, SIZE, 60, 33)):
        tracker.update(f.frame_ads)
        assert not tracker.mixing, i


def test_pipeline_leaves_a_dissolve_alone_and_resumes_after_it():
    pipe = build_default(device="cpu")
    edited = []
    for frame, w in _dissolve("closeup_only", "board_battle"):
        r = pipe.process(frame.copy())
        if .1 < w < 1:
            assert not r.edited
            np.testing.assert_array_equal(r.output, frame)
        elif w == 1:
            edited.append(r.edited)
    assert edited[-1]
    assert sum(edited) >= len(edited) - 4


def test_reset_forgets_the_mix():
    tracker = ShotTracker()
    for frame, w in _dissolve("board_battle", "closeup_only"):
        tracker.update(frame)
        if w > .5:
            break
    assert tracker.mixing
    tracker.reset()
    assert not tracker.mixing
