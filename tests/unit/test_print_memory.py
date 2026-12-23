"""Print keeps its place on the boards. A puck or a player does not."""
import numpy as np

from cleanfeed.guard import ForegroundGuard
from cleanfeed.printmem import PUCK, PrintMemory, shade

ROWS, WIDTH = 32, 480


def _world(seed=3):
    rng = np.random.default_rng(seed)
    world = np.full((ROWS, 900, 3), 208, np.float32)
    world[3:29, 60:260] = (40, 40, 40)
    for x in range(80, 240, 16):
        world[9:23, x:x + 7] = 225                 # light letters on a black panel
    world[3:29, 330:480] = (30, 180, 230)
    for x in range(350, 460, 14):
        world[10:22, x:x + 6] = 30                 # black letters on a yellow panel
    world[4:28, 560:760] = (36, 30, 170)
    return (world + rng.normal(0, 1.5, world.shape)).clip(0, 255).astype(np.uint8)


def _view(world, x):
    return world[:, x:x + WIDTH].copy()


def _run(frames, dx=0., scores=None, x0=0):
    memory = PrintMemory()
    out = []
    for i, strip in enumerate(frames):
        score = np.full((ROWS, WIDTH), -5., np.float32) if scores is None else scores[i]
        out.append(memory.update(strip, x0, dx if i else 0., score).same)
    return out


def test_dark_and_coloured_print_is_known_within_three_frames():
    world = _world()
    result = _run([_view(world, 0)] * 4)
    assert not result[0].any() and not result[1].any()
    assert result[2].mean() > .97


def test_print_is_followed_through_a_pan():
    world = _world()
    step = 6
    result = _run([_view(world, i * step) for i in range(8)], dx=-step)
    seen = result[-1][:, :WIDTH - 4 * step]
    assert seen.mean() > .95


def test_moving_puck_is_never_print():
    world = _world()
    for start, row in ((70, 14), (300, 6), (520 - 160, 24)):
        frames, spots = [], []
        for i in range(8):
            strip, x = _view(world, 0), start + 12 * i - 40
            strip[row:row + 3, max(0, x):x + 9] = 16
            frames.append(strip)
            spots.append(np.s_[row:row + 3, max(0, x):x + 9])
        for known, spot in zip(_run(frames), spots, strict=True):
            assert known[spot].mean() < .35, (start, row)


def test_likely_player_is_neither_released_nor_learned():
    world = _world()
    frames, scores = [], []
    for i in range(12):
        strip = _view(world, 0)
        score = np.full((ROWS, WIDTH), -5., np.float32)
        if i < 9:                                   # stands still, then leaves
            strip[:, 300:324] = (30, 30, 36)
            score[:, 300:324] = 6.
        frames.append(strip)
        scores.append(score)
    result = _run(frames, scores=scores)
    assert not any(r[:, 300:324].any() for r in result[:9])
    assert not result[9][:, 300:324].any()          # nothing is known about the board behind yet
    assert result[11][:, 300:324].mean() > .95


def test_board_behind_a_passing_player_is_remembered():
    world = _world()
    frames, scores = [], []
    for i in range(9):
        strip = _view(world, 0)
        score = np.full((ROWS, WIDTH), -5., np.float32)
        if 4 <= i < 8:
            strip[:, 100:124] = (170, 40, 40)
            score[:, 100:124] = 6.
        frames.append(strip)
        scores.append(score)
    assert _run(frames, scores=scores)[8][:, 100:124].mean() > .95


def test_new_advertisement_needs_fresh_evidence():
    world, other = _world(), _world()
    other[3:29, 60:260] = (20, 20, 20)
    other[8:24, 90:230:3] = (200, 60, 60)
    result = _run([_view(world, 0)] * 5 + [_view(other, 0)] * 8)
    panel = np.s_[8:24, 90:230]
    assert result[5][panel].mean() < .3
    assert result[-1][panel].mean() > .8


def test_reset_forgets_the_shot():
    world = _world()
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for _ in range(4):
        memory.update(_view(world, 0), 0, 0., score)
    memory.reset()
    assert not memory.update(_view(world, 0), 0, 0., score).same.any()


def _streak(strip, x, row, alpha, length=14):
    """A puck smeared by motion: a faint, short darkening of whatever is behind it."""
    spot = np.s_[row:row + 4, x:x + length]
    strip[spot] = (strip[spot] * (1 - alpha) + 24 * alpha).astype(np.uint8)
    return spot


def test_faint_streak_beside_black_letters_is_reported():
    """Seen in the synthetic suite: a 19% puck over yellow, next to black type."""
    world = _world()
    for step in (0, 3):
        memory = PrintMemory()
        score = np.full((ROWS, WIDTH), -5., np.float32)
        for i in range(8):
            strip = _view(world, 40 + i * step)
            spot = _streak(strip, 300 + 14 * i - i * step, 12, .19) if i >= 4 else None
            seen = memory.update(strip, 0, -float(step) if i else 0., score)
            if spot is not None:
                # The core is found on plain yellow. The guard grows from
                # there, so the fainter ends and the letters stay whole too.
                assert seen.changed[spot].mean() > .3
                kept = ForegroundGuard._unrecognised(seen, 32.)
                assert kept[spot].all()
                assert kept.mean() < .06
                quiet = np.ones((ROWS, WIDTH), bool)
                quiet[8:20, spot[1].start - 6:spot[1].stop + 6] = False
                assert seen.changed[quiet].mean() < .01


def test_fractional_pan_does_not_look_like_foreground():
    import cv2

    world = cv2.GaussianBlur(_world(), (0, 0), .8)
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for i in range(9):
        shift = np.float32([[1, 0, -2.37 * i], [0, 1, .3 * (i % 2)]])
        strip = cv2.warpAffine(world, shift, (WIDTH, ROWS), borderMode=cv2.BORDER_REPLICATE)
        # The thumbnail estimate is off by more than a pixel.
        seen = memory.update(strip, 0, -2.37 + (1.4 if i % 2 else -1.1) if i else 0., score)
    assert seen.changed.mean() < .01
    assert seen.same[:, :WIDTH - 12].mean() > .97


def test_a_lingering_puck_is_not_learned_as_print():
    world = _world()
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for i in range(16):
        strip = _view(world, 0)
        if i >= 4:
            strip[14:17, 280 + i // 4:286 + i // 4] = 18
        seen = memory.update(strip, 0, 0., score)
        if i >= 4:
            assert seen.changed[14:17, 280 + i // 4:286 + i // 4].all()


def test_smeared_puck_over_lettering_is_found_by_its_average():
    """No single pixel stands out here: letters differ by 185 levels, the puck by 17%."""
    world = _world()
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for i in range(10):
        strip = _view(world, 0)
        if i >= 5:
            spot = _streak(strip, 90 + 14 * (i - 5), 13, .17)
        seen = memory.update(strip, 0, 0., score)
        if i >= 5:
            kept = ForegroundGuard._unrecognised(seen, 32.)
            assert kept[spot].mean() > .95
            assert kept.mean() < .06


def test_animated_panel_gives_no_evidence_either_way():
    world = _world()
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for i in range(30):
        strip = _view(world, 0)
        strip[3:29, 60:260] = ((40, 40, 170), (170, 90, 30), (30, 150, 40))[i // 2 % 3]
        seen = memory.update(strip, 0, 0., score)
    panel = np.s_[6:26, 90:230]
    assert not seen.same[panel].any()
    assert not seen.changed[panel].any() and not seen.smear[panel].any()
    assert seen.same[:, 330:470].mean() > .97


def test_someone_before_a_colour_cycling_panel_is_not_taken_for_print():
    """A display that fades from magenta to red took the stick before it along."""
    world = _world()
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for i in range(24):
        strip = _view(world, 0)
        strip[2:30, 40:330] = (24 + 10 * (i % 20), 40, 240 - 9 * (i % 20))
        if i >= 6:
            strip[14:18, 150:200] = (205, 205, 210)
        seen = memory.update(strip, 0, 0., score)
        if i >= 8:
            assert seen.same[14:18, 150:200].mean() < .05


def test_memory_restarts_when_nothing_matches():
    rng = np.random.default_rng(5)
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for _ in range(6):
        memory.update(_view(_world(), 0), 0, 0., score)
    other = np.repeat(np.repeat(rng.integers(20, 230, (ROWS // 4, WIDTH // 8, 3), np.uint8), 4, 0), 8, 1)
    seen = memory.update(other, 0, 0., score)
    assert not seen.same.any() and not seen.changed.any() and not seen.smear.any()


def test_whip_pan_is_followed_beyond_the_camera_estimate():
    """The thumbnail estimate can be off by a third in a hard pan."""
    world = _world()
    memory = PrintMemory()
    score = np.full((ROWS, WIDTH), -5., np.float32)
    for i in range(5):
        seen = memory.update(_view(world, 48 * i), 0, -33. if i else 0., score)
    assert seen.same[:, :WIDTH - 160].mean() > .95


def test_undetected_smear_is_laid_over_the_clean_board():
    field = np.full((32, 60, 3), 230., np.float32)
    veil = np.zeros((32, 60), np.float32)
    veil[14:17, 20:34] = .15
    out = shade(field, veil)
    assert np.allclose(out[15, 25], 230 * .85 + 24 * .15)
    assert np.array_equal(out[:13], field[:13]) and np.all(field == 230)
    assert shade(field, np.zeros_like(veil)) is field


def _smears_with(opacities):
    """Dark smears of the given opacity on a flat bright board, each 10 wide."""
    board = np.full((32, 480, 3), 200., np.float32)
    diff = np.zeros_like(board)
    for k, opacity in enumerate(opacities):
        diff[14:19, 30 + 50 * k:40 + 50 * k] = opacity * (PUCK - 200.)
    return PrintMemory._smears(board, diff, np.ones((32, 480), bool), 16.)[0]


def test_a_few_equal_smears_are_all_believed():
    found = _smears_with([.5] * 5)
    assert all(found[16, 35 + 50 * k] for k in range(5))


def test_many_equal_smears_are_lettering_out_of_register():
    assert not _smears_with([.4] * 8).any()


def test_a_strong_smear_stands_out_from_lettering_out_of_register():
    found = _smears_with([.4] * 7 + [.95])
    assert found[16, 385] and not found[:, :330].any()


def _player_while_the_board_changes(after, steps, stay=6):
    """A player covers a spot while the board turns from white to ``after`` in ``steps`` pictures, then leaves."""
    before, after = np.full((ROWS, WIDTH, 3), 200, np.float32), after.copy()
    for x in (*range(8, 80, 14), *range(412, 470, 14)):
        before[8:24, x:x + 6] = after[8:24, x:x + 6] = 40     # print that stays
    memory, spot = PrintMemory(), np.s_[4:, 200:226]
    for i in range(4 + steps + stay):
        share = min(1., max(0, i - 3) / steps)
        strip = (before + share * (after - before)).astype(np.uint8)
        score = np.full((ROWS, WIDTH), -5., np.float32)
        if 3 < i < 4 + steps:
            strip[spot] = (30, 25, 120)
            score[spot] = 6.
        seen = memory.update(strip, 0, 0., score)
        if i == 4 + steps:
            left = seen
    return left, seen, spot


def _advertisement():
    after = np.full((ROWS, WIDTH, 3), 200, np.float32)
    after[3:29, 90:400] = (90, 50, 40)
    for x in range(100, 390, 18):
        after[9:23, x:x + 7] = 225
    return after


def test_an_advertisement_that_fades_in_behind_a_player_is_not_taken_for_an_object():
    for steps in (12, 50):
        left, later, spot = _player_while_the_board_changes(_advertisement(), steps)
        assert left.changed[spot].mean() < .05, steps
        assert later.same[spot].mean() > .9, steps


def test_an_advertisement_that_is_switched_behind_a_player_is_not_taken_for_an_object():
    left, later, spot = _player_while_the_board_changes(_advertisement(), 1)
    assert left.changed[spot].mean() < .05
    assert later.same[spot].mean() > .9


def test_a_slight_change_of_light_does_not_erase_what_is_behind_a_player():
    left, _, spot = _player_while_the_board_changes(np.full((ROWS, WIDTH, 3), 194, np.float32), 20)
    assert left.known[spot].mean() > .95
