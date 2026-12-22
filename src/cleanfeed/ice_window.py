"""Short lookahead for confirmed ice prints in recording exports.

Only timing and affine predictions travel between frames. Ink, lighting and
foreground protection always come from the frame about to be rendered.
"""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass

import cv2
import numpy as np

from .ice import WIDTH, _gray

_LOOKAHEAD = 64
_PICTURE_BUDGET = 400 * 1024**2
_RAMP = 8


@dataclass
class _Hit:
    patch: tuple
    matrix: np.ndarray | None
    fade: int


def _overlaps(a, b):
    x, y, r, t = a
    u, v, w, h = b
    area = max(0, min(w, r) - max(x, u)) * max(0, min(t, h) - max(y, v))
    return area > .12 * min((r - x) * (t - y), (w - u) * (h - v))


class IceFrame:
    """Snapshot of one frame before the forward tracker advances."""

    def __init__(self, analysis, tracker, small, boxes, width):
        self.data, _, self.cut = analysis
        self.hits = {}
        self.small = small
        self.boxes = boxes
        self.scale = width / WIDTH
        if self.data is None:
            return
        patches = self.data["ice"]
        if len(patches) != len(tracker.matches):
            # A third-party tracker may supply its own patches.
            self.data = None
            return
        for patch, (owner, raw) in zip(patches, tracker.matches, strict=True):
            matrix = owner.matrix.copy() if owner.matrix is not None else None
            self.hits[owner] = _Hit((*patch[:2], raw, *patch[3:]), matrix, owner.fade)

    def backfill(self, probe, prediction, *, bracketed=False):
        """Require a fresh alignment to the reference and tightly bound drift."""
        frame = self.small
        if frame.shape[1] != WIDTH:
            frame = cv2.resize(frame, (WIDTH, round(len(frame) * WIDTH / frame.shape[1])))
        gray = _gray(frame)
        mat = probe._align(gray, prediction)
        if mat is None:
            mat = probe._edge_lock(gray, prediction)
        # With two nearby measured endpoints we can test their projection
        # directly. A player can deprive the optical flow solver of corners.
        if bracketed and (mat is None or np.max(np.abs(
                cv2.transform(probe.corners[None], mat - prediction))) > 3):
            mat = prediction
        if mat is None or np.max(np.abs(cv2.transform(probe.corners[None], mat - prediction))) > 6:
            return None
        # Optical flow can prefer a player's uniform. Evaluate the transformed
        # reference itself, including occluded samples and clipping boundaries.
        x, y = cv2.transform(probe.ink_xy, mat)[:, 0].T
        visible = (x >= 0) & (x < WIDTH - 1) & (y >= 0) & (y < len(frame) - 1)
        partial = np.mean(visible) < .55
        if partial and (np.mean(visible) < .095 or visible.sum() < 28 or y.min() < 0 or y.max() >= len(frame) - 1):
            return None
        aligned = cv2.warpAffine(gray, mat, probe.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        error = cv2.absdiff(aligned, probe.gray)[probe.ink][visible]
        ink = aligned[probe.ink][visible]
        if bracketed and not partial:
            # Require a fresh signal from separated pieces of the print.
            # A blank white patch, blackout or a head crossing the template
            # alone must never authorize a bridge.
            good = (error < 25) & (ink < probe.white - 23)
            if good.sum() < max(28, .22 * len(ink)):
                return None
            pts = probe.ink_xy[visible, 0]
            if np.ptp(pts[good, 0]) < .30 * np.ptp(pts[:, 0]):
                return None
        elif np.mean(error < 32) < (.72 if partial else .68) or np.mean(ink < probe.white - 18) < .58:
            return None
        patch = probe.patch(frame, mat, self.data["g"], self.scale, self.boxes)
        if patch is None or any(_overlaps(patch[0], h.patch[0]) for h in self.hits.values()):
            return None
        return _Hit(patch, mat, 0)


class IceWindow:
    """Bounded reverse verification and symmetric release for file exports."""

    def __init__(self, frame_bytes=0):
        # Only saved files have a reverse pass. Bound the picture queue on
        # large frames (e.g. 4K) as well as limiting the time horizon.
        self.limit = min(_LOOKAHEAD, max(_RAMP, _PICTURE_BUDGET // max(frame_bytes, 1)))
        self.pending = deque()
        self.strengths = {}
        self.first = True

    def append(self, picture):
        self.pending.append(picture)
        if len(self.pending) >= 4:
            for owner, hit in picture.hits.items():
                if hit.fade == 3 and hit.matrix is not None:
                    self._verify(owner)
        if len(self.pending) > self.limit:
            self.finish()
            return True
        return False

    def _verify(self, owner):
        frames = list(reversed(self.pending))
        if any(f.cut or owner not in f.hits for f in frames[:3]):
            return
        # Seed from two already measured positions. The cloned probe shares
        # only immutable template data with the forward tracker.
        probe = copy(owner)
        probe.age = 2
        mat = frames[2].hits[owner].matrix
        self._bridge(owner, frames, mat)
        probe.velocity = mat[:, 2] - frames[1].hits[owner].matrix[:, 2]
        for f in frames[3:]:
            if f.data is None or owner in f.hits:
                break
            guess = mat.copy()
            guess[:, 2] += probe.velocity
            hit = f.backfill(probe, guess)
            if hit is None:
                break
            f.hits[owner] = hit
            probe.velocity = hit.matrix[:, 2] - mat[:, 2]
            mat = hit.matrix
            if f.cut:
                break

    @staticmethod
    def _bridge(owner, frames, recent):
        """Fill a short interruption only if every picture confirms the print.

        Coordinates come from the two sides of the gap. No image, matte or
        player pixels are copied across time. Reject the whole proposal on a
        cut, missing rail, overlay, overlapping logo or unverified sample.
        """
        for j in range(3, min(29, len(frames))):
            f = frames[j]
            if f.cut or f.data is None:
                return
            if owner in f.hits:
                break
        else:
            return
        early = f.hits[owner]
        if j <= 3 or early.matrix is None or early.fade < 3:
            return
        delta = (recent - early.matrix) / (j - 2)
        if np.max(np.abs(delta[:, 2])) > 12 or np.max(np.abs(delta[:, :2])) > .045:
            return
        probe = copy(owner)
        probe.age = 3
        probe.velocity = delta[:, 2]
        recovered = []
        for k in range(j-1, 2, -1):
            f = frames[k]
            guess = early.matrix + (j-k) * delta
            hit = f.backfill(probe, guess, bracketed=True)
            if hit is None:
                return
            recovered.append((f, hit))
        for f, hit in recovered:
            f.hits[owner] = hit

    def _handoff(self, before, owner, step):
        """A new crop of the same print can take over without a visible loss."""
        if step + 2 > len(self.pending) or not owner.neutral:
            return None
        old = before.hits[owner]
        if old.matrix is None or 0 < old.fade < 3:
            return None
        after = self.pending[step - 1]
        left, top, _, _ = old.patch[0]
        a = old.patch[2]
        for other, hit in after.hits.items():
            if other in before.hits or not other.neutral or hit.matrix is None:
                continue
            if not _overlaps(old.patch[0], hit.patch[0]):
                continue
            # Reject a transient lock. Require overlapping alpha on
            # measured ink inside the two crops.
            if any(f.cut or other not in f.hits or f.hits[other].matrix is None
                   for f in (self.pending[step], self.pending[step + 1])):
                continue
            b = hit.patch[2]
            dx = round((hit.patch[0][0] - left) / after.scale)
            dy = round((hit.patch[0][1] - top) / after.scale)
            moved = cv2.warpAffine(b, np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[::-1])
            smaller = min(np.count_nonzero(a > 127), np.count_nonzero(b > 127))
            common = np.count_nonzero((a > 127) & (moved > 127))
            if smaller >= 45 and common > .56 * smaller:
                return other
        return None

    def finish(self):
        f = self.pending.popleft()
        previous, self.strengths = self.strengths, {}
        opening, self.first = f.cut or self.first, False
        if f.data is None:
            return
        patches = []
        for owner, hit in f.hits.items():
            # Cuts and end-of-file are hard boundaries, never fade toward
            # them. A genuine loss within the shot is a soft boundary.
            remaining = _RAMP
            successor = owner
            for step, nxt in enumerate(self.pending, 1):
                if step >= _RAMP or nxt.cut:
                    break
                if owner not in nxt.hits:
                    before = f if step == 1 else self.pending[step - 2]
                    replacement = self._handoff(before, owner, step)
                    if replacement is None:
                        remaining = step
                    elif step == 1:
                        successor = replacement
                    break
            level = 0 if f.cut else previous.get(owner, 0)
            # Preserve a confirmed first-picture acquisition. Otherwise
            # suppress isolated false starts and attack from the first
            # verified picture, even if recovered by the reverse pass.
            if not level and remaining < 4 and len(self.pending) >= remaining:
                continue
            level = _RAMP if opening else min(_RAMP, max(hit.fade, level + 1))
            self.strengths[successor] = level
            patch = hit.patch
            left, _, right, _ = patch[0]
            edge = left == 0 or right >= round(f.scale * WIDTH)
            if owner.near == "oval" and (edge or patch[0][3] >= round(len(f.small) * f.scale)):
                remaining = min(_RAMP, remaining * 3)
                if edge:
                    level = min(_RAMP, 2 * level)
            elif hit.matrix is not None and edge:
                # At a crop boundary the apparent size of the print is
                # already shrinking. Do not fade it back into view for
                # eight frames before its last verified stroke leaves.
                if remaining < _RAMP and remaining <= len(self.pending):
                    last = f if remaining == 1 else self.pending[remaining - 2]
                    x0, _, x1, _ = last.hits[owner].patch[0]
                    if (x0 == 0 or x1 >= round(f.scale * WIDTH)) and x1 - x0 <= right - left:
                        remaining = min(_RAMP, remaining * 3)
                if level < _RAMP and (right - left) < .65 * owner.w * f.scale:
                    level = min(_RAMP, 3 * level)
            strength = min(level, remaining)
            if strength < _RAMP:
                # A logo leaving the picture has its own perspective fade.
                # Cap opacity instead of multiplying two fades together.
                peak = cv2.minMaxLoc(patch[2])[1]
                cap = 255 * strength / _RAMP
                if peak > cap:
                    alpha = cv2.convertScaleAbs(patch[2], alpha=cap / peak)
                    patch = (*patch[:2], alpha, *patch[3:])
            patches.append(patch)
        f.data["ice"] = patches
