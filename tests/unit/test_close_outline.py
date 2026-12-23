"""The final outline on close boards: print beside players goes, sticks, heads and gloves stay."""
from concurrent.futures import Future

import cv2
import numpy as np
import pytest

import cleanfeed.close as close
from cleanfeed.close import ROWS, CloseOutline, gaps, grow, white_on_white
from cleanfeed.frames import CpuFrame
from cleanfeed.geometry import BoardGeometry
from cleanfeed.pipeline import _outline, build_default
from cleanfeed_eval.synth import SyntheticBroadcast

W, H, TOP, HEIGHT = 640, 160, 40, 56
BOARD, PRINT, GLOVE = (208, 211, 214), (40, 44, 190), (30, 28, 28)


def _geometry(x0=4):
    top = np.full(W - 2 * x0, float(TOP))
    return BoardGeometry(x0, W - x0, top + HEIGHT, top + 1.25 * HEIGHT, top, np.ones(len(top), bool), 1.)


def _picture(player=None, stick=None):
    """Lettering on white boards, with a dark player and a thin raised stick before it."""
    f = np.full((H, W, 3), 90, np.uint8)
    f[TOP:TOP + HEIGHT + 1] = BOARD
    cv2.putText(f, "TIRE RACK HOCKEY", (30, TOP + 43), cv2.FONT_HERSHEY_DUPLEX, 1.7, PRINT, 6, cv2.LINE_AA)
    f[TOP + HEIGHT + 1:TOP + HEIGHT + 15] = (30, 190, 240)
    truth = np.zeros((H, W), np.uint8)
    if player is not None:
        cv2.ellipse(truth, (player, TOP + 50), (20, 38), 0, 0, 360, 1, -1)
    if stick is not None:
        cv2.line(truth, (stick, TOP + HEIGHT), (stick + 34, TOP + 6), 1, 4)
    f[truth > 0] = GLOVE
    return cv2.GaussianBlur(f, (3, 3), .6), truth > 0


def _strip(picture, rows=ROWS):
    g = _geometry()
    y = (TOP + (np.arange(rows) + .5) / rows * HEIGHT).round().astype(int)
    return picture[y][:, g.x0:g.x1]


def _draw(outline, picture, g, score, mask):
    looked = outline.look(CpuFrame(picture), g, 0., score)
    return outline.decide(outline.judge(looked, mask), mask).result()


def _sure_it_is_board(strip, *_):
    return np.full(strip.shape[:2], -20., np.float32)


def _run(outline, player=None, stick=None, wide=24):
    """The boards alone first, then the player. Returns kept, found, truth, print and the older outline."""
    g = _geometry()
    empty = _picture()[0]
    none = np.zeros((32, g.width), bool)
    for _ in range(6):
        _draw(outline, empty, g, np.full(none.shape, -7., np.float32), none)
    picture, truth = _picture(player, stick)
    body = _strip(truth, 32)
    if stick is not None:
        # The main network sees no more of the stick than the end in the player's hands.
        body = body & (np.arange(32)[:, None] > 26) if player is None else _strip(_picture(player)[1], 32)
    score = np.where(cv2.erode(body.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, 6., -5.).astype(np.float32)
    mask = cv2.dilate(body.astype(np.uint8), np.ones((9, 2 * wide + 1), np.uint8)) > 0
    keep, found = _draw(outline, picture, g, score, mask)
    ink = np.abs(_strip(empty).astype(int) - BOARD).max(2) > 60
    beside = ink & (cv2.dilate(_strip(truth).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    return keep, found, _strip(truth), beside, np.repeat(mask, ROWS // 32, 0)


def test_print_beside_a_player_goes_and_the_player_stays():
    keep, found, truth, ink, mask = _run(CloseOutline(), player=300)
    assert (ink & mask).sum() > 250
    assert (keep & ink & mask).sum() < .15 * (ink & mask).sum()
    assert (keep | found)[truth & mask].mean() > .995


def test_a_raised_stick_that_was_missed_comes_back():
    keep, found, truth, ink, mask = _run(CloseOutline(), stick=300, wide=2)
    kept = keep & mask | found
    assert (truth & ~mask).sum() > .7 * truth.sum()
    assert kept[truth].mean() > .85
    assert (kept & ink).sum() < .02 * ink.sum()


def test_a_find_far_from_players_needs_a_second_vote(monkeypatch):
    def a_ring(strip, *_):
        odds = np.full(strip.shape[:2], -9., np.float32)
        odds[10:50, 80:100] = 9
        return odds

    outline = CloseOutline()
    monkeypatch.setattr(outline, "_odds", a_ring)
    g = _geometry()
    score = np.full((32, g.width), -3., np.float32)
    empty = np.zeros(score.shape, bool)
    picture = _picture()[0]
    assert not _draw(outline, picture, g, score, empty)[1].any()
    score[10:14, 70:80] = 2
    assert _draw(outline, picture, g, score, empty)[1].sum() > 600


def test_something_unlike_the_known_print_is_kept_whatever_the_network_says(monkeypatch):
    outline = CloseOutline()
    monkeypatch.setattr(outline, "_odds", _sure_it_is_board)
    keep, found, truth, _, mask = _run(outline, player=430)
    core = cv2.erode((truth & mask).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    assert keep[core].mean() > .97
    assert not found.any()


def test_a_sure_player_is_never_cut(monkeypatch):
    outline = CloseOutline()
    monkeypatch.setattr(outline, "_odds", _sure_it_is_board)
    g = _geometry()
    score = np.full((32, g.width), -6., np.float32)
    score[:, 200:240] = close.SURE + 1
    keep, _ = _draw(outline, _picture()[0], g, score, score > 0)
    assert keep[:, 202:238].all()


def test_a_white_jersey_before_a_bare_white_board_is_not_painted_over():
    board = np.full((ROWS, 120, 3), 226, np.uint8)
    board[20:40, 10:40] = PRINT
    seen = np.full((ROWS, 120), 6, np.uint8)
    now = board.copy()
    now[:, 70:100] = 240
    out = white_on_white(now, board.astype(np.float32), seen)
    assert out[:, 69:101].all() and out.sum() == ROWS * 32
    # Print that was replaced by white, or a place never seen before, says nothing.
    now[20:40, 10:40] = 240
    assert not white_on_white(now, board.astype(np.float32), seen)[:, :60].any()
    assert not white_on_white(now, board.astype(np.float32), seen * 0).any()


def test_the_likely_rest_follows_from_a_sure_spot_only():
    likely = np.zeros((ROWS, 60), bool)
    likely[np.arange(40), np.arange(40)] = True
    likely[10:20, 50:55] = True
    sure = np.zeros_like(likely)
    sure[39, 39] = True
    out = grow(likely, sure)
    assert out[np.arange(40), np.arange(40)].all()
    assert out.sum() == 40
    assert not grow(likely, sure & False).any()


def test_holes_in_a_player_are_filled_and_the_open_board_is_not():
    player = np.zeros((ROWS, 200), bool)
    player[10:, 60:120] = True
    whole = player.copy()
    player[25:40, 80:95] = False
    # A crack from the hole to the board, two pixels wide.
    player[30:32, 60:80] = False
    np.testing.assert_array_equal(player | gaps(player), whole)
    window = whole.copy()
    window[20:50, 70:110] = False
    assert not gaps(window).any()
    assert not gaps(np.zeros((ROWS, 200), bool)).any()


def test_a_zoom_or_a_reset_starts_the_memory_again():
    outline = CloseOutline()
    _run(outline, player=300)
    assert outline.print.plate is not None
    scale = outline.scale
    g = _geometry()
    g.kick_top = g.kick_top + 6
    _draw(outline, _picture()[0], g, np.full((32, g.width), -6., np.float32), np.zeros((32, g.width), bool))
    assert outline.scale != scale
    assert outline.print.age.max() <= 1
    outline.reset()
    outline.worker.submit(int).result()
    assert outline.scale is None and outline.print.plate is None


def test_an_error_on_the_other_thread_is_not_lost(monkeypatch):
    outline = CloseOutline()

    def broken(*_):
        raise ValueError("broken")

    monkeypatch.setattr(outline, "_odds", broken)
    with pytest.raises(ValueError, match="broken"):
        _run(outline, player=300)


def test_the_finer_outline_corrects_the_older_one_both_ways():
    mask = np.zeros((32, 9), bool)
    mask[:, 2:6] = True
    keep = np.ones((ROWS, 9), bool)
    keep[:10, 3] = False
    found = np.zeros((ROWS, 9), bool)
    found[50:, 8] = True
    more = np.zeros((32, 9), bool)
    more[4, 0] = True
    done = Future()
    done.set_result((keep, found))
    out = _outline({"fg_strip": mask, "finer": (done, more)})
    assert out.shape == (ROWS, 9)
    assert out[8:10, 0].all() and out[:, 0].sum() == 2
    assert not out[:10, 3].any() and out[10:, 3].all()
    assert out[50:, 8].all() and not out[:50, 8].any()
    assert _outline({"fg_strip": mask, "finer": None}) is mask
    assert _outline({"fg_strip": None, "finer": None}) is None


@pytest.mark.gpu
def test_both_processors_draw_the_same_outline():
    a, b = _run(CloseOutline(False), player=300, stick=420), _run(CloseOutline(True), player=300, stick=420)
    assert (a[0] != b[0]).mean() < .001
    assert (a[1] != b[1]).mean() < .001


def test_whole_pictures_with_close_boards():
    """Exact truth at 720p: little print is left near players, and what is of the game stays as it was."""
    p = build_default(device="cpu")
    left = near = hurt = game = 0
    for i, gt in enumerate(SyntheticBroadcast("white_jerseys", (1280, 720), 14, 47)):
        out = p.process(gt.frame_ads.copy()).output.astype(int)
        if i < 8:
            continue
        seen, clean = gt.frame_ads.astype(int), gt.frame_clean.astype(int)
        fg = gt.fg_alpha > .02
        ink = (gt.ad_mask > 0) & ~fg & (np.abs(seen - clean).max(2) > 24)
        ink &= cv2.dilate(fg.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        near += ink.sum()
        left += (ink & (np.abs(out - clean).max(2) > 24)).sum()
        game += fg.sum()
        hurt += (fg & (np.abs(out - seen).max(2) > 6) & (np.abs(out - clean).max(2) > 6)).sum()
    assert near > 2000 and game > 50000
    assert left < .3 * near
    assert hurt < .003 * game


def test_a_wrongly_guessed_rink_line_stays_removed():
    """The main rules guess lines from few signs. What they drop later must not come back."""
    pictures = [gt.frame_ads for gt in SyntheticBroadcast("white_jerseys", (1280, 720), 5, 47)]

    def run(guess):
        pipeline = build_default(device="cpu")
        update = pipeline.guard.update

        def with_guess(*args, **kwargs):
            result = update(*args, **kwargs)
            pipeline.guard.lines = np.union1d(pipeline.guard.lines, guess).astype(int)
            return result

        pipeline.guard.update = with_guess
        return [pipeline.process(f.copy()).output for f in pictures][-1]

    assert np.array_equal(run(np.arange(300, 306)), run(np.zeros(0, int)))
