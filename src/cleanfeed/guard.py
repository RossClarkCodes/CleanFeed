"""Foreground segmentation in board coordinates, with a short-term change detector.

The input includes glass above the cap and ice below the kick plate. The network
only votes on which original pixels to keep. It never generates RGB values.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .frames import GpuFrame
from .geometry import BoardGeometry, _centre
from .ink import filter_print
from .outline import OutlineNet
from .printmem import PUCK, PrintMemory

# Rows 16..47 correspond exactly to the 32 samples used by the compositor.
FACE = slice(16, 48)
_CONTEXT_ROWS = 80
# Repeated print is released where the network leans towards background. A dark
# stick across dark lettering looks like the print behind it, and a goal net is
# mostly gaps. Ask for a clear background score within reach of a player and in
# columns where the kick plate is hidden.
RELEASE_BELOW, RELEASE_NEAR = -2., -4.5
REACH, DARK = 1., 110       # share of the board height, grey level
# A black jersey in front of black print looks the same as the print alone. The
# network leans only weakly towards background there, print by itself scores
# lower still.
RELEASE_INK, INK, INK_REACH = -6.2, 60, .25      # score, grey level, board heights
# Rows and columns around recognised foreground that are never released. The
# outline of the network is about a pixel tight on frames and shafts.
FRINGE_ROWS, FRINGE_COLS = 5, 3
# The mask leaves a rim of print around a player. Where the print behind is known
# and differs from the player and from black equipment by at least APART levels,
# a pixel with less than these shares of either colour is board. Never decide
# this way against the network.
APART, OF_PLAYER, OF_BLACK, RIM_BELOW = 80., .03, .01, -2.
# Frame displacements kept unconditionally at the leading edge of a fast pan.
PAN_MARGIN = 1.


class _CudaGuard:
    """The same folded convolutions as guard.onnx, in channels-last half precision."""

    def __init__(self):
        import torch

        self.t = torch
        self.layers = []
        with np.load(Path(__file__).with_name("guard.npz"), allow_pickle=False) as data:
            for i in range(16):
                weight = torch.from_numpy(data[f"w{i}"]).cuda().contiguous(memory_format=torch.channels_last)
                bias = torch.from_numpy(data[f"b{i}"]).cuda()
                self.layers.append((weight, bias))

    def __call__(self, strip, width):
        t = self.t
        f = t.nn.functional
        data = t.as_tensor(strip, device="cuda", dtype=t.float32)
        x = f.interpolate(data[None], (80, width), mode="bilinear", align_corners=False)
        x = (x / 127.5 - 1).to(dtype=t.float16, memory_format=t.channels_last)
        skips = []
        for i, (weight, bias) in enumerate(self.layers):
            if i in (2, 4, 6):
                skips.append(x)
            if i in (9, 11, 13):
                x = t.cat([f.interpolate(x, scale_factor=2), skips.pop()], dim=1)
            x = f.conv2d(x, weight, bias, stride=2 if i in (2, 4, 6) else 1, padding=1 if i != 15 else 0)
            if i != 15:
                x.relu_()
        return x[0, 0, FACE].float().cpu().numpy()


def _component_mask(flags, labels):
    """Use the byte lookup kernel for the common small set of components."""
    if len(flags) > 256:
        return flags[labels]
    table = np.zeros(256, np.uint8)
    table[:len(flags)] = flags
    return cv2.LUT(labels.astype(np.uint8), table).view(flags.dtype)


def _ignore_synchronised_print(changes, strip, score, occ):
    """Do not protect coordinated flashes of ink as new moving objects.

    Require lots of weakly scored arrivals with the same hue in distant
    parts of the band. Leave neutral, dark and occluded samples alone.
    This affects only the extra frame-difference cue.
    """
    if changes is None or changes.shape[1] < 720 or cv2.countNonZero(changes) < 40:
        return
    x, y = cv2.findNonZero(changes).reshape(-1, 2).T
    if np.ptp(x) < .23 * changes.shape[1]:
        return
    colors = strip[y, x].astype(np.uint8)[None]
    hsv = cv2.cvtColor(colors, cv2.COLOR_BGR2HSV)[0]
    blocked = cv2.dilate(occ[None].astype(np.uint8), np.ones((1, 13), np.uint8))[0]
    safe = (score[y, x] < -3) & (blocked[x] == 0)
    safe &= (hsv[:, 1] >= 50) & (hsv[:, 2] >= 113) & (cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY)[0] > 62)
    if safe.sum() < 36:
        return
    hue = hsv[:, 0].astype(int)
    dominant = np.bincount(hue[safe], minlength=180).argmax()
    delta = abs(hue - dominant)
    match = safe & (np.minimum(delta, 180 - delta) <= 9)
    if match.sum() < 36:
        return
    distant = np.abs(x[match] - np.median(x[match])) > .20 * changes.shape[1]
    if distant.sum() >= 4:
        changes[y[match], x[match]] = 0


class ForegroundGuard:
    def __init__(self, cuda=False):
        self.cuda = _CudaGuard() if cuda else None
        self.net = None if cuda else cv2.dnn.readNetFromONNX(str(Path(__file__).with_name("guard.onnx")))
        self.print = PrintMemory()
        self.outline = OutlineNet()
        self.reset()

    def reset(self):
        self.reference = None
        self.motion = None
        self.moving = None
        self.score = None
        self.context = None
        self.print.reset()
        self.veil = None       # opacity of faint puck smears, (32, width) float32
        self.tight = None      # outline on distant boards, (32, width) bool
        self.lines = np.zeros(0, int)  # columns of painted rink lines
        self.judged = None     # called with the score on close boards, before the rules that take longer
        self.pixels = None     # the single picture pixels it was drawn on, (32, width, 3)

    def _predict(self, access, g):
        height = g.kick_top - g.board_top
        context = replace(g, board_top=g.board_top - .5 * height, kick_top=g.kick_top + height)
        width = 8 * int(np.clip(round(4 * g.width / max(1., _centre(height))), 8, 160))
        if self.cuda and isinstance(access, GpuFrame):
            data = access.sample_strip_t(context, _CONTEXT_ROWS)
            logits = self.cuda(data, width)
            self.context = data.permute(1, 2, 0).contiguous().cpu().numpy()
            strip = self.context[FACE]
        else:
            data = access.sample_strip(context, _CONTEXT_ROWS)
            self.context = data
            strip = data[FACE].copy()
            if self.cuda:
                logits = self.cuda(data.transpose(2, 0, 1), width)
            else:
                blob = cv2.dnn.blobFromImage(data, 1 / 127.5, (width, 80), (127.5,) * 3)
                self.net.setInput(blob)
                logits = self.net.forward()[0, 0, FACE]
        return strip, cv2.resize(logits, (g.width, 32), interpolation=cv2.INTER_LINEAR)

    def _changes(self, strip, x0, dx):
        """Keep small arrivals over a stable panel, including white on white.

        Compare only overlapping columns. An ad swap or large camera movement
        invalidates this cue, without interrupting the independent spatial key.
        """
        last = self.reference
        self.reference = (strip, x0)
        if last is None:
            return None
        prev, old_x = last
        off = int(round(x0 - old_x - dx))
        left, right = max(0, -off), min(strip.shape[1], prev.shape[1] - off)
        if right - left < strip.shape[1] * .75:
            return None
        a, b = strip[:, left:right], prev[:, left + off:right + off]
        current = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        # Reject a poor registration before computing either colour envelope.
        delta = cv2.absdiff(current, cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
        if cv2.countNonZero(cv2.compare(delta, 30, cv2.CMP_GT)) / delta.size > .06:
            return None
        kernel = np.ones((3, 5), np.uint8)
        floor = cv2.cvtColor(cv2.erode(b, kernel), cv2.COLOR_BGR2GRAY)
        ceiling = cv2.cvtColor(cv2.dilate(b, kernel), cv2.COLOR_BGR2GRAY)
        flat = ceiling - floor < 14
        white = (current > 196) & (floor > 175) & (current > ceiling + 9)
        dark = (current < 115) & (current < floor - 35)
        change = np.zeros(strip.shape[:2], np.uint8)
        change[:, left:right] = flat & (dark | white)
        return change

    def _moving_streaks(self, gray, x0, dx, height, score):
        """Recover a blurred puck even when it crosses similarly dark lettering.

        In board coordinates, look for darkening at a new location and
        brightening where a dark streak appeared on the preceding frame.
        This three-frame cue is independent of the colour of the panel.
        """
        last = self.motion
        self.motion = (gray, x0, None)
        if last is None:
            return None
        prev, old_x, old_detail = last
        h, w = gray.shape
        # A pan can move both ends of the detected band independently.
        # Fractional translation matters at the edges of high-contrast print.
        shift = dx + old_x - x0
        mat = np.float32([[1, 0, shift], [0, 1, 0]])
        stationary = shift == 0. and prev.shape == gray.shape
        prior = prev if stationary else cv2.warpAffine(prev, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        a, b = cv2.blur(gray, (7, 3)), cv2.blur(prior, (7, 3))
        delta = (b - a) / (cv2.max(a, b) + 30.)
        detail = delta - cv2.blur(delta, (1, 11))
        # Dense residuals indicate an ad change or failed registration.
        if cv2.countNonZero((np.abs(detail) > .065).view(np.uint8)) / detail.size > .05:
            return None
        self.motion = (gray, x0, detail)
        if old_detail is None:
            return None
        candidate = (detail > .069) & (delta > .087)
        candidate[:3] = candidate[-3:] = False
        # At closer range the spatial model can also distinguish individual
        # letters. Avoid leaving pieces of text in a moving or zooming shot.
        if height >= 28:
            # A misregistered slogan produces many short, aligned streaks.
            # Reserve this extra guard for a genuinely dark core or a likely
            # foreground object once the camera resolves the board.
            candidate &= (score > -.25) | ((gray < 59) & (score > -2.6)) | ((gray < 39) & (delta > .19))
        if not candidate.any():
            return None
        # A max filter exceeds a threshold iff at least one input does.
        # Apply the wide dilation to bytes only, after checking for a dark core.
        previous = old_detail if stationary else cv2.warpAffine(old_detail, mat, (w, h))
        departure = (previous > .04) & (detail < -.04)
        reach = max(8, round(.95 * height))
        nearby = cv2.dilate(departure.view(np.uint8), np.ones((7, 2 * reach + 1), np.uint8))
        candidate &= nearby > 0
        if not candidate.any():
            return None
        busy = cv2.blur((np.abs(detail) > .045).astype(np.float32), (39, 21))
        candidate &= busy < .18
        # The blur extends along the travel direction. Leave two samples
        # for subpixel smear and registration without widening vertically.
        radius = round(.27 * height) + 2
        return cv2.dilate(candidate.astype(np.uint8), np.ones((5, 2 * radius + 1), np.uint8))

    @staticmethod
    def _player_colour(seen, score, strip):
        """Colour of the nearest visible part of a player, and how much of it is near."""
        core = cv2.erode(((score > 1.5) | (seen.changed & (score > -1))).astype(np.float32), np.ones((3, 3), np.uint8))
        if seen.behind is None or not core.any():
            return None
        image = strip.astype(np.float32)
        colour = weight = None
        # From ever wider surroundings.
        for size in ((9, 7), (21, 11), (41, 21)):
            w = cv2.blur(core, size)
            c = cv2.blur(image * core[..., None], size) / np.maximum(w, 1e-4)[..., None]
            if colour is None:
                colour, weight = c, w
            else:
                far = weight < .02
                colour[far], weight[far] = c[far], w[far]
        return colour, weight

    @staticmethod
    def _settled(seen, score, gray, hidden, height):
        """Known print with nothing in front of it, going by all the evidence."""
        person = ((score > 0) | seen.changed).view(np.uint8)
        person = cv2.morphologyEx(person, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        doubt = cv2.dilate(person, np.ones((15, 2 * round(REACH * float(height)) + 1), np.uint8)) > 0
        doubt &= gray < DARK
        doubt[:, hidden] = True
        fringe = cv2.dilate(person, np.ones((FRINGE_ROWS, FRINGE_COLS), np.uint8)) > 0
        columns = cv2.dilate(person.max(0)[None], np.ones((1, 2 * round(INK_REACH * float(height)) + 1), np.uint8))
        below = np.where(doubt, np.float32(RELEASE_NEAR), np.float32(RELEASE_BELOW))
        below[(columns > 0) & (gray < INK)] = RELEASE_INK
        return seen.same & ~fringe & (score < below)

    @staticmethod
    def _rim(seen, score, player):
        """Board beside a player, told apart by the print that is known there."""
        candidate = seen.same & (score < RIM_BELOW)
        if player is None or not candidate.any():
            return np.zeros(score.shape, bool)
        colour, weight = player
        toward = colour - seen.behind
        apart = (toward * toward).sum(2)
        share = (seen.diff * toward).sum(2) / np.maximum(apart, 1.)
        darker = np.float32(PUCK) - seen.behind
        black = (darker * darker).sum(2)
        ink = (seen.diff * darker).sum(2) / np.maximum(black, 1.)
        return (candidate & (weight > .005) & (apart > APART ** 2) & (black > APART ** 2)
                & (share < OF_PLAYER) & (ink < OF_BLACK))

    @staticmethod
    def _unrecognised(seen, height):
        """Keep whatever stands in front of known print, recognised or not.

        The ends of a smear are fainter than its core, so widen those a little.
        """
        found = seen.changed.astype(np.uint8)
        # Isolated samples are compression noise.
        found &= cv2.boxFilter(found, cv2.CV_16U, (5, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) >= 4
        reach = 2 * max(2, round(.12 * float(height))) + 1
        return found | cv2.dilate(seen.smear.view(np.uint8), np.ones((5, reach), np.uint8))

    def update(self, access, g: BoardGeometry, dx: float, occ: np.ndarray):
        strip, score = self._predict(access, g)
        self.score = score
        height = _centre(g.kick_top - g.board_top)
        if self.judged is not None and height >= 32:
            self.judged(score)
        changes = self._changes(strip, g.x0, dx)
        _ignore_synchronised_print(changes, strip, score, occ)
        # A goal net leaves gaps in the hidden kick plate. Close them.
        gap = 2 * max(2, round(.6 * float(height))) + 1
        hidden = cv2.morphologyEx(np.pad(occ.astype(np.uint8), gap)[None], cv2.MORPH_CLOSE,
                                  np.ones((1, gap), np.uint8))[0, gap:-gap] > 0
        # Letters are resolved on closer boards, and the stroke rules below tell
        # them from equipment. A fast puck darkens those boards no more than a
        # letter that is slightly out of register, so the memory cannot help.
        distant = height < 32
        self.tight = None
        if distant:
            seen = self.print.update(cv2.convertScaleAbs(strip), g.x0, dx, score, height=float(height))
            self.veil = seen.veil
        else:
            self.print.reset()
            self.veil = None
        # A weak prediction is useful along the outline of a player. In the
        # middle of a graphic require stronger support before keeping a blob.
        candidate = (score > -2.6).view(np.uint8)
        # With 8-connectivity there is at most one isolated component
        # per 2x2 cell of the 32-row strip.
        kind = cv2.CV_16U if candidate.size < 65535 * 2 else cv2.CV_32S
        n, labels = cv2.connectedComponents(candidate, ltype=kind)
        support = np.zeros(n, bool)
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        settled = np.zeros(score.shape, bool)
        if distant:
            player = self._player_colour(seen, score, strip)
            settled = self._settled(seen, score, gray, hidden, height)
        # A single saturated full-width graphic can have line art resembling
        # a stick. Look for dark equipment or contact with the ice before
        # retaining disconnected strokes in this case.
        colors = strip[7:26:6, ::6]
        # The fixed strip samples four rows, so both middle values
        # always contribute to the median.
        mid = 2 * colors.shape[1]
        ordered = np.partition(colors.reshape(-1, 3), (mid-1, mid), axis=0)
        dominant = ordered[mid-1:mid+1].mean(0)
        solid = np.ptp(dominant) > 68 and (np.abs(colors - dominant).max(2) < 23).mean() > .55
        if solid:
            support[labels[(score > -.8) & (gray < 65)]] = True
            support[labels[-5:, occ][score[-5:, occ] > 0]] = True
        else:
            support[labels[(score > 3.6) | ((score > 1.3) & (gray < 42))]] = True
            support[labels[-5:, occ]] = True
        # Do not require a full silhouette from an object entering the shot.
        support[labels[:, [0, -1]]] = True
        # Against lettering a blurred puck can score weakly even though
        # its dark core is still visible. Expand about that core, including
        # its faint trailing edge, without preserving the whole text blob.
        # Dark coloured ink against a light background often mimics that
        # shape. Only boost weak predictions in a dark neighbourhood or
        # where the core itself is close to black.
        b, green, red = cv2.split(strip)
        peak = cv2.max(b, cv2.max(green, red))
        chroma = peak - cv2.min(b, cv2.min(green, red))
        panel = cv2.blur(gray, (19, 19))
        dark = (chroma < 16) | (peak < 48) | (panel < 114)
        # On a distant board a motion-blurred puck may have only one
        # dark sample. Widen the guard in proportion to that uncertainty.
        unresolved = np.clip((32. - height) / 12., 0., 1.)
        if height >= 32:
            weak = (score > -2.25) & (gray < 49)
            dark |= (panel < 100) & (gray < 40)
        else:
            weak = (score > -2.25 - 1.85 * unresolved) & (gray < 49 + 6 * unresolved)
            dark |= (panel < 100 + 55 * unresolved) & (gray < 40)
        # Black type on white boards also triggers the two puck cues below.
        # Exclude tall, high-contrast connected strokes from these *extra*
        # cues. The silhouette, motion and rail guards still take precedence.
        # Keep small isolated marks, dark panels and unresolved distant views.
        # Only weak pixels contribute to core, all below 49 here.
        if height >= 32 and cv2.countNonZero(cv2.compare(gray, 49, cv2.CMP_LT)):
            # Join the dot of a printed letter to its stem. A small
            # horizontal mark in open space still receives puck protection.
            strokes = cv2.morphologyEx((gray < 90).view(np.uint8), cv2.MORPH_CLOSE,
                                       np.ones((5, 1), np.uint8))
            _, ids, stats, _ = cv2.connectedComponentsWithStats(strokes, ltype=kind)
            tall = stats[:, cv2.CC_STAT_HEIGHT] >= 7
            tall[0] = False
            if tall.any():
                bright = cv2.dilate((gray > 115).view(np.uint8), np.ones((13, 13), np.uint8))
                dark &= ~(_component_mask(tall, ids) & (bright > 0) & (score < -.5))
        # Darkness alone is not evidence of a puck where the same dark print
        # has been in this place on the board before.
        core = (weak & dark & ~settled & ((gray < 40) | (score > -2.2))).astype(np.uint8)
        trail = max(3 + round(2 * unresolved), round(.14 * height))
        shadow = cv2.dilate(core, np.ones((9, 2 * trail + 1), np.uint8))
        support[0] = False
        mask = _component_mask(support, labels).view(np.uint8) | shadow
        if distant:
            # Places where something puck-like is protected. Dark clothing that
            # belongs to a recognised body is not a puck.
            body = cv2.morphologyEx((score > 1.5).view(np.uint8), cv2.MORPH_OPEN,
                                    np.ones((9, max(3, round(.3 * float(height)))), np.uint8))
            loose = (cv2.dilate(body, np.ones((5, 3), np.uint8)) == 0).view(np.uint8)
            small = cv2.dilate(core & loose, np.ones((9, 2 * trail + 1), np.uint8))
            # The faint edge of a stick shows mostly the print behind it.
            thin = cv2.dilate((score > 0).view(np.uint8) & loose, np.ones((5, 5), np.uint8)) > 0
        if changes is not None:
            mask |= changes
            if distant:
                small |= changes
        # Preserve painted rink lines crossing the kick plate and narrow
        # obstructions that run from the ice through the board.
        through = cv2.morphologyEx(occ[None].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
        # Only occluded columns can support a continuous painted stripe.
        # Skip the source-frame read entirely if none are plausible.
        columns, lines = np.flatnonzero(through[0]), []
        if columns.size:
            sample = strip[3:-3:3, columns]
            constant = np.ptp(sample, axis=0).max(axis=1) < 65
            if constant.any():
                columns = columns[constant]
                base = np.rint((g.kick_bottom[columns] + g.kick_top[columns]) * .5).astype(int).clip(0, access.height - 1)
                kick = access.sample_points(base[None], (columns + g.x0)[None])[0]
                continuous = np.abs(sample[:, constant].mean(0) - kick).max(axis=1) < 52
                # A neutral white post can match plain boards behind it.
                painted = (np.ptp(kick, axis=1) > 38) | (kick.max(axis=1) < 135)
                mask[:, columns[continuous & painted]] = 1
                # Blue and red. A black helmet below a black panel looks like a post.
                lines = columns[continuous & (np.ptp(kick, axis=1) > 38)]
        # A flying puck can be barely darker than a dark ad, and occupy
        # only a couple of scanlines after motion blur.
        dip = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 1), np.uint8))
        faint = ((gray < 39) & (dip > 4) & dark & ~settled).astype(np.uint8)
        streak = cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8))
        streak = cv2.dilate(streak, np.ones((5, 7), np.uint8))
        mask |= streak
        if distant:
            small |= streak
        radius = int(np.clip(round(height / 30), 1, 4))
        fast_pan = abs(dx) > .025 * access.width
        if fast_pan:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
            radius += 2
        mask = cv2.dilate(mask, np.ones((3, 2 * radius + 1), np.uint8))
        if solid:
            # Avoid carrying solid ad pixels into the safety fringe.
            db, dg, dr = dominant
            fringe = (np.abs(b - db) < 20) & (np.abs(green - dg) < 20) & (np.abs(red - dr) < 20)
            mask[fringe & (score < -2.)] = 0
        if self.context is not None:
            mask = filter_print(self.context, score, occ, height, mask, gray, changes)
        # The safety fringe around a player also covers print beside them.
        if distant:
            mask[settled & ~thin] = 0
            small = cv2.dilate(small, np.ones((5, 5), np.uint8))
            mask[self._rim(seen, score, player) & ~thin & (small == 0)] = 0
            mask |= self._unrecognised(seen, height)
        moving = self._moving_streaks(gray, g.x0, dx, height, score)
        self.moving = moving
        if moving is not None:
            mask |= moving
        if height < 36:
            # White tape over a white panel can leave only a faint grey
            # line at distance. Keep local, low-contrast dips near a player.
            # Restrict the fringe to light, neutral pixels too.
            clear = (gray > 175) & (chroma < 23)
            nearby = cv2.dilate((score > 1).astype(np.uint8), np.ones((25, 2 * round(.9 * height) + 1), np.uint8))
            tape = clear & (nearby > 0) & (dip > 3) & (dip < 35)
            tape = cv2.dilate(tape.astype(np.uint8), np.ones((5, 5), np.uint8)) & clear
            mask |= tape
        if distant:
            # A single open pixel inside a puck-like mark belongs to it.
            mask[:, 1:-1] |= mask[:, :-2] & mask[:, 2:] & small[:, 1:-1]
        if fast_pan:
            # During a whip pan there is no temporal evidence for newly
            # visible columns. Keep clipped silhouettes at the trailing edge too.
            # The rail fit also uses the previous frame. Allow two frame
            # displacements at the leading edge when that fit extrapolates.
            margin = min(int(np.ceil(PAN_MARGIN * abs(dx))) + radius, int(.22 * access.width))
            mask[:, :margin if dx > 0 else 2] = 1
            mask[:, -(margin if dx < 0 else 2):] = 1
        self.lines = np.asarray(lines, int)
        if distant:
            # The rules above err on the wide side. Draw the final line here.
            self.tight, self.pixels = self.outline(access, g, seen, score, mask, float(height))
            # Rink lines painted on the boards are not in its training scenes.
            self.tight[:, lines] = True
            # Nor is white tape on white boards. Pale print seen before is not tape.
            self.tight |= (tape > 0) & ~seen.same
            mask = self.tight.astype(np.uint8)
        return strip, mask.astype(bool)

