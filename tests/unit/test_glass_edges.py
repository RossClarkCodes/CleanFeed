from types import SimpleNamespace

import numpy as np

from cleanfeed import glass, scorebug


def test_stationary_red_statistics_below_recognized_clock(monkeypatch):
    tracker = scorebug.ScorebugTracker()
    monkeypatch.setattr(scorebug, "_is_graphic", lambda *args: args[-2] == 28)
    monkeypatch.setattr(scorebug, "_side_extent", lambda *args: (12, 9, 195, 52))
    image = np.zeros((360, 640, 3), np.uint8)
    tracker.update(image, (1280, 720), True)
    image[49:69, 23:150] = (29, 25, 184)
    # First appearance is not yet a confirmed static panel.
    assert tracker.update(image, (1280, 720), False)[0][-1] == 104
    assert tracker.update(image, (1280, 720), False)[0][-1] == 140
    image[49:69, 23:150] = 0
    assert tracker.update(image, (1280, 720), False)[0][-1] == 104


def test_extension_requires_both_margins_and_clear_glass():
    chroma = np.zeros((120, 240), np.uint8)
    panel = glass.Panel(130., 186., 88., 0., 24., True)
    chroma[65:87, 130:204] = 248
    assert glass._entering_end(chroma, panel, 186.) > 196.
    chroma[65:76] = 0
    assert glass._entering_end(chroma, panel, 186.) == 186.
    chroma[20:94, 130:204] = 248
    assert glass._entering_end(chroma, panel, 186.) == 186.


def test_flash_near_screen_border_cannot_extend_distant_white_panel(monkeypatch):
    tracker = glass.GlassTracker()
    panel = glass.Panel(18., 120., 84., -.07, 21.)
    tracker.tracks = [glass._Track(panel)]
    tracker.index = 1
    image = np.zeros((360, 640, 3), np.uint8)
    board = SimpleNamespace(x0=0, width=640, board_top=np.full(640, 121.))
    monkeypatch.setattr(glass, "_snap", lambda *args, **kwargs: glass.Panel(0., 120., 84., -.07, 21.))
    tracker.update(image, board, 640, 0., 0.)
    assert tracker.tracks[0].panel.left >= 16.

