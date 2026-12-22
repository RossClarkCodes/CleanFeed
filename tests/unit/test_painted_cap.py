import numpy as np
import pytest

from cleanfeed.painted_cap import follow_cap


def _bend():
    x = np.arange(640)
    cap = 75 + np.rint(np.maximum(0, x - 395) * .36)
    image = np.full((360, len(x), 3), 70, dtype=np.uint8)
    for i, start in enumerate(cap.astype(int)):
        image[start - 4:start, i] = (42, 33, 136)
        image[start:start + 34, i] = 179
        if 490 <= i <= 624:
            image[start + 3:start + 22, i] = (56, 40, 27)
    kick = cap + 34
    rail = cap + .15 + np.clip((x - 500) / 8., 0, 10.)
    return image, x, kick, rail, cap


@pytest.mark.parametrize("mirror", [False, True])
def test_correct_painted_cap_only_through_supported_bend(mirror):
    image, x, kick, rail, cap = _bend()
    if mirror:
        image, kick, rail = image[:, ::-1], kick[::-1], rail[::-1]
    result = follow_cap(image, x, kick, rail)
    if mirror:
        result = result[::-1]
        rail = rail[::-1]
    np.testing.assert_array_equal(result[:480], rail[:480])
    np.testing.assert_allclose(result[565:615], cap[565:615], atol=1.25)


def test_player_occlusion_does_not_extend_cap():
    image, x, kick, rail, cap = _bend()
    image[:, 542:582] = (48, 32, 19)
    result = follow_cap(image, x, kick, rail)
    np.testing.assert_array_equal(result[553:571], rail[553:571])
    np.testing.assert_allclose(result[598:612], cap[598:612], atol=1.25)


def test_skip_when_cap_or_dark_panel_is_unsupported():
    image, x, kick, rail, _ = _bend()
    missing = image.copy()
    missing[:, 400:544] = 75
    missing[:, 549:] = 75
    np.testing.assert_array_equal(follow_cap(missing, x, kick, rail), rail)
    pale = image.copy()
    pale[image[:, :, 0] == 56] = 177
    np.testing.assert_array_equal(follow_cap(pale, x, kick, rail), rail)
    np.testing.assert_array_equal(follow_cap(image, x[:380], kick[:380], rail[:380]), rail[:380])
    level = np.full(len(x), 80.)
    np.testing.assert_array_equal(follow_cap(image, x, level + 34., level), level)


