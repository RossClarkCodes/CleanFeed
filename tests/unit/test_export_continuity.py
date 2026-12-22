"""Cleanup fades on tracker loss, without carrying image data across time."""

from types import SimpleNamespace

import numpy as np
import pytest

from cleanfeed.continuity import composite, transitions


def _plan(flags, cuts=(), fps=60):
    results = [(i, SimpleNamespace(edited=bool(ok), shot_cut=i in cuts)) for i, ok in enumerate(flags)]
    out = list(transitions(iter(results), fps))
    assert [(i, r) for i, r, _ in out] == results
    return np.array([a for _, _, a in out])


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_suppress_brief_lock_then_fade_on_both_sides(fps):
    n = round(.2 * fps)
    plan = _plan([0] + [1] * n + [0] + [1] * (3 * n) + [0], fps=fps)
    assert not plan[:n + 2].any()
    run = plan[n+2:-1]
    assert np.all(np.diff(run[:n]) > 0)
    assert np.array_equal(run, run[::-1])
    assert np.all(run[n:2*n] == 1)


def test_cuts_and_file_ends_are_clean_boundaries():
    assert list(_plan([1, 1, 1, 0, 1, 1], cuts=[0, 2, 3, 4])) == [1, 1, 1, 0, 1, 1]
    assert np.all(_plan([1] * 21) == 1)
    assert _plan([]).size == 0


@pytest.mark.parametrize(("rail", "height", "expected"), [(.54, .14, 0), (.54, .07, 1), (.31, .14, 1)])
def test_low_camera_suppresses_close_board_edits_only(rail, height, expected):
    frame = np.zeros((360, 640, 3), np.uint8)
    geometry = SimpleNamespace(kick_top=np.full(640, rail * 360), board_top=np.full(640, (rail - height) * 360))
    result = SimpleNamespace(edited=True, debug={"geometry": geometry})
    assert [a for _, _, a in transitions([(frame, result)] * 17, 60)] == [expected] * 17


def test_first_edited_frame_is_bounded_in_memory():
    pulled = []

    def stream():
        for i in range(200):
            pulled.append(i)
            yield i, SimpleNamespace(edited=True)

    plan = transitions(stream(), 120)
    assert next(plan)[0] == 0 and len(pulled) <= 13
    assert len(list(plan)) == 199


def test_composite_keeps_source_pixels_and_foreground():
    raw = np.arange(120, dtype=np.uint8).reshape(4, 10, 3)
    edit = raw.copy()
    edit[1:3] += 24
    assert composite(raw, edit, 0) is raw
    assert composite(raw, edit, 1) is edit
    half = composite(raw, edit, .5)
    assert np.array_equal(half[0], raw[0])
    assert np.array_equal(half[1:3], raw[1:3] + 12)
    assert np.array_equal(raw, np.arange(120).reshape(4, 10, 3))


@pytest.mark.gpu
def test_tensor_transition_agrees_with_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    raw = np.arange(120, dtype=np.uint8).reshape(4, 10, 3)
    edit = np.full_like(raw, 200)
    for opacity in _plan([0] + [1] * 20):
        gpu = composite(torch.as_tensor(raw, device="cuda"), torch.as_tensor(edit, device="cuda"), opacity)
        assert np.max(np.abs(composite(raw, edit, opacity).astype(int) - gpu.cpu().numpy())) <= 1
