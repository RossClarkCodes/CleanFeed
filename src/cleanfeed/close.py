"""The final outline of players on close boards.

Seen from close by, letters are as large as gloves and helmets. The older rules
keep a wide margin around players, and the print in it stays visible. They also
lose raised sticks and other thin things in front of print. Here a second network
looks again with twice the rows, together with the print that was seen in the
same place before. It was trained on real broadcasts. The print of a whole shot,
before and after each picture, gave the exact outlines.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .outline import CHANNELS, inputs, unexplained
from .printmem import Evidence, PrintMemory, _highest, _lowest

ROWS = 64
# Log odds that a pixel belongs to the game. Within the older outline doubt counts
# for the game. Outside of it the network has to be sure before print comes back.
# From such a sure spot the likely rest of a stick or a glove follows.
KEEP, FOUND, REST = -1., 3.5, 1.5
# A find further than this from everything the main network recognises needs its vote as well.
ALONE = 12
# Never cut away anything where the main network is this sure of a player.
SURE = 5.
# Remembered print is stretched when the camera zooms. Start again beyond this.
ZOOM = .03
# The network looks this many columns around anything that may be part of the game.
MARGIN, HINT = 64, -3.5
BLOCK = 256
# A gap inside a player of up to this many pixels is part of the player, not a window.
GAP = 400
# White boards are at least this bright, and a white jersey before them stands out this much.
PALE, BRIGHTER = 150, 6


def white_on_white(strip, behind, times):
    """Something white before a bare white board. There is no print to remove, so leave it alone."""
    def pale(image):
        low, high = _lowest(image), _highest(image)
        return (low > PALE) & (high - low < 45)

    behind = np.rint(behind).astype(np.uint8)
    new = (times >= 2) & (_lowest(cv2.subtract(strip, behind)) > BRIGHTER) & pale(strip) & pale(behind)
    # One pixel more than was eroded, for the edge that is half board.
    core = cv2.erode(new.view(np.uint8), np.ones((7, 7), np.uint8))
    return cv2.dilate(core, np.ones((9, 9), np.uint8)) > 0


def grow(likely, sure):
    """The connected parts of ``likely`` that hold something ``sure``."""
    _, label = cv2.connectedComponents(likely.view(np.uint8), connectivity=8)
    hit = np.zeros(int(label.max()) + 1, bool)
    hit[label[sure]] = True
    hit[0] = False
    return hit[label]


def gaps(outline):
    """Small holes in an outline, also those that only a thin crack connects to the board."""
    whole = cv2.morphologyEx(outline.view(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # The ice below closes a gap, the open board on the other sides does not.
    empty = cv2.copyMakeBorder(1 - whole, 1, 0, 1, 1, cv2.BORDER_CONSTANT, value=1)
    _, label, stats, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < GAP
    small[0] = False
    small[label[0, 0]] = False
    return (small[label[1:, 1:-1]] | (whole > 0)) & ~outline


class _CudaNet:
    """close.onnx with half precision on the graphics card."""

    warm = False

    def __init__(self):
        import torch

        self.t = torch
        with np.load(Path(__file__).with_name("close.npz"), allow_pickle=False) as data:
            self.w = {k: torch.from_numpy(data[k]).cuda().half() for k in data.files}
        if not _CudaNet.warm:
            # The first strip of every width takes many times longer. Not during a game.
            _CudaNet.warm = True
            for width in range(BLOCK, 9 * BLOCK, BLOCK):
                self(torch.zeros((1, CHANNELS, ROWS, width), device="cuda", dtype=torch.half))

    def inputs(self, strip, seen, score, mask, height):
        """The same as ``outline.inputs``, without the empty channel of faint pucks."""
        t, wide = self.t, -strip.shape[1] % BLOCK

        layers = [*cv2.split(strip), mask.view(np.uint8)]
        if seen.behind is not None:
            layers += [*cv2.split(np.rint(seen.behind).astype(np.uint8)), seen.times, seen.known.view(np.uint8)]
        layers = np.stack([*(layer.astype(np.float32) for layer in layers), score])
        # Few different widths, or every new one takes many times longer.
        layers = t.from_numpy(np.pad(layers, ((0, 0), (0, 0), (0, wide)), mode="edge")).cuda()
        now = layers[:3]
        x = now.new_zeros((1, CHANNELS, *now.shape[1:]))
        x[0, :3] = now / 127.5 - 1
        if seen.behind is not None:
            old, times = layers[4:7], layers[7]
            met = times > 0
            x[0, 3:6] = (old / 127.5 - 1) * met
            x[0, 6:9] = ((now - old) / 40).clamp_(-3, 3) * met
            x[0, 9] = times.clamp(max=6) / 6
            x[0, 10] = layers[8]
        x[0, 11] = layers[-1].clamp(-8, 8) / 4
        x[0, 12] = height / 32
        x[0, 13] = layers[3]
        return x.half()

    def _conv(self, name, x, stride=1):
        f = self.t.nn.functional
        return f.relu_(f.conv2d(x, self.w[name + ".w"], self.w[name + ".b"], stride=stride, padding=1))

    def __call__(self, x):
        t, c = self.t, self._conv
        with t.no_grad():
            def up(y):
                return t.nn.functional.interpolate(y, scale_factor=2)

            f = c("f", x)
            a = c("a1", c("a0", x, 2))
            b = c("b1", c("b0", a, 2))
            e = c("c2", c("c1", c("c0", b, 2)))
            y = c("d2", c("d1", c("d0", e, 2)))
            y = c("uc1", c("uc0", t.cat((up(y), e), 1)))
            y = c("ub1", c("ub0", t.cat((up(y), b), 1)))
            y = c("ua1", c("ua0", t.cat((up(y), a), 1)))
            y = c("o0", t.cat((up(y), f), 1))
            y = t.nn.functional.conv2d(y, self.w["o1.w"], self.w["o1.b"])
            return y[0, 0].float().cpu().numpy()


class CloseOutline:
    """Runs beside the older rules, on a thread of its own. Pictures are worked on in order.

    ``look`` starts as soon as the main network has judged a picture, ``judge``
    when there is a first rough outline, and ``decide`` once the older rules are
    done with it. Each returns a future, the ticket for the next.
    """

    def __init__(self, cuda=False):
        self.cuda = _CudaNet() if cuda else None
        self.net = None if cuda else cv2.dnn.readNetFromONNX(str(Path(__file__).with_name("close.onnx")))
        self.print = PrintMemory()
        self.scale = None
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="cleanfeed-close")

    def reset(self):
        self.worker.submit(self._reset)

    def _reset(self):
        self.print.reset()
        self.scale = None

    def look(self, access, g, dx, score):
        """Take what is needed from the picture and compare it with the print that is known."""
        height = float(np.median(g.kick_top - g.board_top))
        return self.worker.submit(self._look, access.sample_strip(g, ROWS), g.x0, height, dx, score)

    def judge(self, ticket, mask):
        """Run the network. ``mask`` is the rough outline, (32, width) bool."""
        return self.worker.submit(self._judge, ticket, mask)

    def decide(self, ticket, mask):
        """A future of two (ROWS, width) bool masks for ``mask``, the older outline, (32, width) bool.

        The first says which of its pixels stay, the second what it has missed.
        """
        return self.worker.submit(self._decide, ticket, mask)

    def _look(self, strip, x0, height, dx, score):
        if self.scale is None or abs(self.scale * height / ROWS - 1) > ZOOM:
            self.scale = ROWS / height
            self.print.reset()
        w = max(16, round(strip.shape[1] * self.scale))
        strip = cv2.convertScaleAbs(cv2.resize(strip, (w, ROWS), interpolation=cv2.INTER_LINEAR))
        sure = cv2.resize(score, (w, ROWS), interpolation=cv2.INTER_LINEAR)
        # The network decides just as well without the slow search for faint pucks.
        seen = self.print.update(strip, x0 * self.scale, dx * self.scale, sure, height=float(ROWS), smears=False)
        return strip, sure, seen, height

    def _judge(self, ticket, mask):
        strip, sure, seen, height = ticket.result()
        w = strip.shape[1]
        wide = cv2.resize(mask.view(np.uint8), (w, ROWS), interpolation=cv2.INTER_NEAREST) > 0
        odds = np.full((ROWS, w), -99., np.float32)
        # Look only where there is something to decide.
        columns = (wide | seen.changed | (sure > HINT)).any(0)
        columns = cv2.dilate(columns[None].astype(np.uint8), np.ones((1, 2 * MARGIN + 1), np.uint8))[0] > 0
        edges = np.flatnonzero(np.diff(np.pad(columns, 1).astype(np.int8)))
        if self.cuda is not None:
            # One wide strip takes hardly longer than a narrow one.
            edges = edges[[0, -1]] if len(edges) else edges
        for left, right in edges.reshape(-1, 2):
            j = slice(left, right)
            part = Evidence(None, None, seen.smear[:, j], None)
            if seen.behind is not None:
                part.known, part.behind, part.times = seen.known[:, j], seen.behind[:, j], seen.times[:, j]
            odds[:, j] = self._odds(strip[:, j], part, sure[:, j], wide[:, j], height / 2)
        odds[:, ~columns] = -99
        keep = (odds > KEEP) | (sure > SURE)
        if seen.behind is not None:
            keep |= unexplained(strip, seen.behind, seen) | white_on_white(strip, seen.behind, seen.times)
        return keep, grow(odds > REST, odds > FOUND), sure > 0

    def _odds(self, strip, seen, sure, wide, height):
        if self.cuda is not None:
            return self.cuda(self.cuda.inputs(strip, seen, sure, wide, height))[:, :strip.shape[1]]
        x = inputs(strip, seen.behind, seen, sure, wide, height)
        # Four halvings inside.
        self.net.setInput(np.pad(x, ((0, 0), (0, 0), (0, 0), (0, -x.shape[3] % 16)), mode="edge"))
        return self.net.forward()[0, 0, :, :x.shape[3]]

    def _decide(self, ticket, mask):
        keep, found, person = ticket.result()
        wide = cv2.resize(mask.view(np.uint8), (keep.shape[1], ROWS), interpolation=cv2.INTER_NEAREST) > 0
        near = cv2.erode((wide & keep & person).view(np.uint8), np.ones((3, 3), np.uint8))
        near = cv2.dilate(near, np.ones((2 * ALONE + 1, 2 * ALONE + 1), np.uint8)) > 0
        found = grow(found, found & (near | person))
        found |= gaps(wide & keep | found)
        return tuple(cv2.resize(m.view(np.uint8), (mask.shape[1], ROWS), interpolation=cv2.INTER_NEAREST) > 0
                     for m in (keep, found))
