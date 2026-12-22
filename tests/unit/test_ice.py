"""Known sponsors only. Preserve the playing surface outside their printed ink."""

import cv2
import numpy as np
import pytest

from cleanfeed.geometry import BoardGeometry
from cleanfeed.ice import IceCleaner, paint_ice


def _rink(offset=0):
    f = np.full((360, 640, 3), (235, 231, 229), np.uint8)
    cv2.line(f, (310, 85), (320, 360), (150, 144, 212), 6)
    cv2.circle(f, (320, 230), 55, (180, 140, 124), 2)
    cv2.circle(f, (125, 140), 5, (155, 177, 203), -1)
    cv2.putText(f, "LOOP", (135 + offset, 148), 0, .84, (175, 122, 137), 3, cv2.LINE_AA)
    top = np.full(640, 85.)
    return f, BoardGeometry(0, 640, top - 4, top, top - 27, np.ones(640, bool), 1.)


def _sample():
    return _rink()[0][116:162, 128:222].copy()


def test_tracks_reference_while_preserving_other_markings():
    cleaner = IceCleaner([_sample()])
    for i in range(16):
        f, g = _rink(i * 2)
        original = f.copy()
        patches = cleaner.update(f, g, 640)
        assert len(patches) == 1
        paint_ice(f, patches)
        assert np.count_nonzero(f != original) > 1000
        assert np.array_equal(f[:, 255:], original[:, 255:])
        assert np.array_equal(f[:, :131], original[:, :131])


def test_puck_and_stick_survive_crossing():
    f, g = _rink()
    cleaner = IceCleaner([_sample()])
    assert cleaner.update(f, g, 640)
    cv2.circle(f, (174, 140), 2, (16, 13, 13), -1)
    cv2.line(f, (141, 151), (184, 120), (49, 58, 55), 1)
    before = f.copy()
    patches = cleaner.update(f, g, 640)
    assert patches
    paint_ice(f, patches)
    dark = before.max(2) < 75
    assert np.array_equal(before[dark], f[dark])
    assert np.count_nonzero(f != before) > 700


def test_no_edits_under_a_graphic_or_after_a_cut():
    cleaner = IceCleaner([_sample()])
    f, g = _rink()
    assert not cleaner.update(f, g, 640, [(145, 120, 200, 136)])
    assert cleaner.update(f, g, 640)
    cleaner.reset()
    assert not cleaner.update(np.full_like(f, 225), g, 640)
    g.kick_bottom[:] = 163
    cleaner.reset()
    assert not cleaner.update(f, g, 640)


def test_new_ad_fades_in_and_bright_flash_keeps_dark_puck():
    f, g = _rink()
    cleaner = IceCleaner([_sample()])
    blank = np.full_like(f, 230)
    for _ in range(4):
        assert cleaner.update(blank, g, 640) == []
    levels = []
    for _ in range(10):
        im = f.copy()
        patches = cleaner.update(im, g, 640)
        paint_ice(im, patches)
        levels.append(int(im[116:162, 128:222].sum()))
    assert levels[0] < levels[5] < levels[7] == levels[-1]
    cv2.circle(f, (153, 133), 6, (255, 255, 255), -1)
    cv2.circle(f, (182, 141), 2, (20, 18, 15), -1)
    patches = cleaner.update(f, g, 640)
    assert patches
    paint_ice(f, patches)
    assert tuple(f[141, 182]) == (20, 18, 15)
    assert tuple(f[133, 153]) == (255, 255, 255)


def test_invalid_profile_and_empty_ice_are_rejected(tmp_path):
    path = tmp_path / "samples.npz"
    for samples in [[], [np.full((32, 160, 3), 230, np.uint8)], [np.full((64, 90), 110, np.uint8)]]:
        np.savez(path, *samples)
        with pytest.raises(ValueError):
            IceCleaner.load(path)


@pytest.mark.gpu
def test_cuda_and_cpu_agree_on_puck_crossing():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    f, g = _rink()
    cleaner = IceCleaner([_sample()])
    assert cleaner.update(f, g, 640)
    cv2.circle(f, (158, 145), 2, (19, 12, 15), -1)
    patches = cleaner.update(f, g, 640)
    assert patches
    device = torch.as_tensor(f[..., ::-1].copy(), device="cuda")
    paint_ice(f, patches)
    paint_ice(device, patches, rgb=True)
    assert cv2.absdiff(f, device.cpu().numpy()[..., ::-1]).max() <= 1
    assert tuple(f[145, 158]) == (19, 12, 15)
