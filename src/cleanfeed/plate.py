"""Ad plate: difference keying in rectified board coordinates.

Virtual dasher-board ads are composited onto the board surface, so in board coordinates (one strip
column per frame column, v = 0 at the board top, 1 at the kick plate) they are a rigid texture
that only translates with the camera. A per-pixel running model of that texture (the "plate")
lets anything that does NOT match it be treated as foreground: sticks, pucks, gloves, the parts of
players that do not cross the kick plate. Only pixels that agree with the plate are learned, so
moving foreground does not leak into it.

Known limitation (documented): foreground that stays perfectly still from the first frames of a
shot is learned as plate. Kick-plate occlusion still protects anything standing on the ice.
"""

from __future__ import annotations

import cv2
import numpy as np

PLATE_ROWS = 32


class AdPlate:
    def __init__(self, tau: float = 26.0, tau_white: float = 9.0, tau_occluded: float = 12.0,
                 alpha: float = 0.15, warm_frames: int = 4,
                 adopt_after: int = 45, reset_frac: float = 0.5):
        self.tau = tau                    # key threshold on coloured/textured ad content (8-bit levels)
        self.tau_occluded = tau_occluded  # tighter threshold in columns occluded at the kick plate
        self.tau_white = tau_white        # tighter threshold where the plate is plain white board:
                                          # white jerseys against white board must still key
        self.alpha = alpha                # EMA rate where the plate agrees with the frame
        self.warm_frames = warm_frames    # observations needed before a plate pixel is trusted
        self.adopt_after = adopt_after    # frames of persistent disagreement before adopting new content
        self.reset_frac = reset_frac      # if this fraction disagrees at once: ads changed -> relearn
        self.reset()

    def reset(self) -> None:
        self.plate: np.ndarray | None = None   # (R, W, 3) float32
        self.age: np.ndarray | None = None     # (R, W) int16: consecutive agreeing observations
        self.miss: np.ndarray | None = None    # (R, W) int16: consecutive disagreeing observations
        self.clean: np.ndarray | None = None   # (R, W) bool: plate pixel was learned while its column
                                               # was NOT occluded at the kick plate (so it is not a player)
        self.x0 = 0.0

    def _cold(self, strip: np.ndarray, x0: int, excl: np.ndarray) -> tuple[np.ndarray, bool]:
        r, w = strip.shape[:2]
        self.plate, self.x0 = strip.copy(), float(x0)
        self.age = np.ones((r, w), np.int16)
        self.miss = np.zeros((r, w), np.int16)
        self.clean = np.broadcast_to(~excl[None, :], (r, w)).copy()
        return np.zeros((r, w), bool), False

    @staticmethod
    def _shift(a: np.ndarray, dx: float, width: int, fill: float) -> np.ndarray:
        """Resample columns so that new column j reads old column j + dx; out-of-range -> fill."""
        src = np.arange(width, dtype=np.float32) + np.float32(dx)
        rows = a.shape[0]
        mx = np.broadcast_to(src[None, :], (rows, width)).astype(np.float32)
        my = np.broadcast_to(np.arange(rows, dtype=np.float32)[:, None], (rows, width)).astype(np.float32)
        interp = cv2.INTER_LINEAR if a.dtype == np.float32 else cv2.INTER_NEAREST
        return cv2.remap(a, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

    def update(self, strip: np.ndarray, x0: int, shift_x: float, exclude_cols: np.ndarray | None = None
               ) -> tuple[np.ndarray, bool]:
        """Feed the current strip (R, W, 3) float32 BGR whose column 0 is frame column x0.

        ``shift_x`` is the camera translation since the previous frame (content moved by +dx).
        Returns (foreground mask (R, W) bool, warm) where warm means the key can be trusted.
        """
        r, w = strip.shape[:2]
        excl = np.zeros(w, bool) if exclude_cols is None else exclude_cols.astype(bool)
        if self.plate is None or self.plate.shape[0] != r:
            return self._cold(strip, x0, excl)
        # previous plate column k sits at frame column prev_x0 + k; it moved by shift_x
        dx = float(x0) - (self.x0 + shift_x)
        plate = self._shift(self.plate, dx, w, 0.0)
        # refine the alignment on the strip itself (sub-pixel; the global estimate comes from a
        # 160 px thumbnail and is only good to ~1-2 px at full resolution)
        if w >= 32:
            win = cv2.createHanningWindow((w, r), cv2.CV_32F)
            (sx, _sy), resp = cv2.phaseCorrelate(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY),
                                                 cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), win)
            if resp > 0.15 and abs(sx) < 8:
                dx -= sx
                plate = self._shift(self.plate, dx, w, 0.0)
        self.last_dx_refine = dx - (float(x0) - (self.x0 + shift_x))
        counters = self._shift(np.dstack([self.age, self.miss, self.clean]).astype(np.float32), dx, w, 0.0)
        age, miss, clean = counters[..., 0], counters[..., 1], counters[..., 2] > 0.99
        new = age < 0.5                                    # columns that just entered the view
        excl_rows = np.broadcast_to(excl[None, :], (r, w))
        if new.any():
            plate = np.where(new[..., None], strip, plate)
            clean = np.where(new, ~excl_rows, clean)
        # misalignment-tolerant residual: how far each pixel lies OUTSIDE the range of plate values
        # in a small neighbourhood (+-2 columns, +-1 row), so residual registration error on ad
        # edges does not key as foreground while a stick over flat ad colour still does
        k = np.ones((3, 5), np.uint8)
        lo, hi = cv2.erode(plate, k), cv2.dilate(plate, k)
        out_of_range = cv2.max(cv2.subtract(strip, hi), cv2.subtract(lo, strip))     # negative -> inside
        diff = out_of_range.max(axis=2)
        pmin = cv2.min(cv2.min(plate[..., 0], plate[..., 1]), plate[..., 2])
        pmax = cv2.max(cv2.max(plate[..., 0], plate[..., 1]), plate[..., 2])
        plain_white = ((pmin > 170) & (pmax - pmin < 30)).astype(np.uint8)
        plain_white = cv2.erode(plain_white, np.ones((3, 7), np.uint8))
        tau = np.where(plain_white > 0, np.float32(self.tau_white), np.float32(self.tau))
        tau = np.where(excl_rows, np.minimum(tau, np.float32(self.tau_occluded)), tau)
        if excl.any():
            # occluded columns: no misalignment tolerance (ambiguous ad edges resolve to "keep")
            direct = np.abs(strip - plate).max(axis=2)
            diff = np.where(excl_rows, direct, diff)
        disagree = (diff > tau) & ~new
        cols_ok = ~excl
        frac = float(disagree[:, cols_ok].mean()) if cols_ok.any() else 0.0
        if frac > self.reset_frac:
            # ad rotation / transition: start over (cold => editing pauses, original shown)
            return self._cold(strip, x0, excl)
        # never let a clean plate pixel learn from an occluded column (a player may be standing there)
        learn = ~disagree & ~(excl_rows & clean)
        clean = clean | (~disagree & ~excl_rows)
        agree_f = learn.astype(np.float32)
        plate += (self.alpha * agree_f)[..., None] * (strip - plate)
        age = np.where(disagree, age, np.minimum(age + 1, 1000))
        miss = np.where(disagree, miss + 1, 0)
        adopt = miss > self.adopt_after                    # persistent change (animated / new ad)
        if adopt.any():
            plate = np.where(adopt[..., None], strip, plate)
            age = np.where(adopt, 1, age)
            miss = np.where(adopt, 0, miss)
            clean = np.where(adopt, ~excl_rows, clean)
        self.plate, self.age, self.miss, self.x0 = plate, age.astype(np.int16), miss.astype(np.int16), float(x0)
        self.clean = clean
        trusted = age >= self.warm_frames
        # kept (not edited): disagreeing pixels, untrusted plate pixels, and in occluded columns any
        # plate pixel that was never seen without the occluder
        fg = (disagree | ~trusted | (excl_rows & ~clean)).astype(np.uint8)
        fg = cv2.dilate(fg, np.ones((3, 5), np.uint8)).astype(bool)
        warm = float(trusted.mean()) > 0.6
        return fg, warm
