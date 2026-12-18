"""Acceptance metrics for CleanFeed, implemented from the comments in ``acceptance.toml``.

Conventions (shared by every metric)
------------------------------------
* ``d(a, b)`` is the per-pixel *max over BGR channels* of ``|a - b|`` on 8-bit frames.
* ``in`` = the frame given to the pipeline (``frame_ads``), ``out`` = ``FrameResult.output``,
  ``clean`` = ground-truth ideal output (``frame_clean``: clean board + identical foreground).
* ``board`` = ground-truth board face (incl. pixels under foreground), ``fg`` = foreground alpha
  > 0.02, ``visible board`` = board & ~fg, ``visible ad`` = ad & ~fg.
* "Eligible" frames: wide-shot frames whose index within the shot is >= ``max_lock_on_frames``
  (the lock-on budget). Coverage, PSNR and flicker are measured on eligible frames only.
* All fractions are pooled over pixels of the whole sequence unless the name says otherwise.

Metric definitions
------------------
foreground.altered_fraction
    #fg pixels with ``d(out,in) > tol_fg`` AND ``d(out,clean) > tol_fg`` / #fg pixels (all frames).
    A foreground pixel is acceptable if it is untouched OR equals the ideal composite; the second
    clause only matters for semi-transparent foreground (motion blur, net mesh, AA edges) over an
    ad, where the ideal output legitimately differs from the input. For opaque foreground
    ``clean == in`` so this is exactly "moved more than tol". ``altered_fraction_strict`` (info)
    drops the second clause.
foreground.max_object_altered_fraction
    max over (frame, object) of altered pixels / pixels of that object (object = pixels where it
    is the top-most layer, ``fg_instances``).
foreground.thin_object_retained
    1 - altered / total, pooled over every pixel of thin objects (sticks, puck, glass stanchions).
outside.altered_fraction
    #(~board & d(out,in) > tol_out) / #(~board), all frames incl. close-ups.
coverage.cleaned_fraction
    #(visible ad & d(out,clean) <= tol_cov) / #visible ad, eligible frames.
board_fidelity.psnr_db
    10 log10(255^2 / MSE), MSE pooled over all BGR values of visible-board pixels, eligible frames
    (capped at 99 dB when MSE == 0).
temporal.mean_flicker / temporal.p99_flicker
    For consecutive eligible frames t-1, t of the same shot and pixels visible board in both:
    ``max_c |(out_t - out_{t-1}) - (clean_t - clean_{t-1})|``; mean and exact 99th percentile.
temporal.max_lock_on_frames
    Per wide shot (sequence start counts as a cut): index within the shot of the first frame
    whose own coverage >= ``coverage.min_cleaned_fraction`` (frames with fewer than
    ``min_ad_px`` visible ad pixels are skipped). A shot that never locks scores its length
    (reported in ``never_locked_shots``). Max over shots.
fallback.non_rink_max_changed_px
    max over close-up/crowd frames of #pixels where out != in in any channel (bit-exact test).
fallback.stale_geometry_frames
    Frames within the first ``stale_window`` (= 2 x lock-on budget) frames after a cut where the
    pipeline changed (``d(out,in) > tol_out``) at least max(16 px, 20% of) the region that was
    board in the last frame of the previous shot but is not board now (both masks dilated by
    3 px). That region is where an edit driven by the previous shot's geometry would land; the
    20% share (a stale edit repaints most of the old ad area) keeps unrelated spill-over, which
    the outside metric already penalises, from being attributed to stale geometry.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cleanfeed_eval.synth import SynthFrame

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_THRESHOLDS = REPO_ROOT / "acceptance.toml"
PSNR_CAP_DB = 99.0


# ----------------------------------------------------------------------------- thresholds
def load_thresholds(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_THRESHOLDS, "rb") as f:
        return tomllib.load(f)


# (threshold key in acceptance.toml, metric key in summary, comparison)
CHECKS: tuple[tuple[str, str, str], ...] = (
    ("foreground.max_altered_fraction", "foreground.altered_fraction", "<="),
    ("foreground.max_altered_fraction_per_object", "foreground.max_object_altered_fraction", "<="),
    ("foreground.thin_object_min_retained", "foreground.thin_object_retained", ">="),
    ("outside.max_altered_fraction", "outside.altered_fraction", "<="),
    ("coverage.min_cleaned_fraction", "coverage.cleaned_fraction", ">="),
    ("board_fidelity.min_psnr_db", "board_fidelity.psnr_db", ">="),
    ("temporal.max_mean_flicker", "temporal.mean_flicker", "<="),
    ("temporal.max_p99_flicker", "temporal.p99_flicker", "<="),
    ("temporal.max_lock_on_frames", "temporal.max_lock_on_frames", "<="),
    ("fallback.non_rink_max_changed_px", "fallback.non_rink_max_changed_px", "<="),
    ("fallback.max_stale_geometry_frames", "fallback.stale_geometry_frames", "<="),
)


def _get(d: dict, dotted: str):
    cur: Any = d
    for k in dotted.split("."):
        cur = cur[k]
    return cur


def evaluate_checks(summary: dict, thresholds: dict) -> list[dict]:
    """Compare a summary to the thresholds. Status: pass | fail | n/a (metric not measurable on
    this sequence, e.g. no close-up frames)."""
    out = []
    for tkey, mkey, op in CHECKS:
        thr = _get(thresholds, tkey)
        val = summary.get(mkey)
        if val is None:
            status = "n/a"
        elif op == "<=":
            status = "pass" if val <= thr else "fail"
        else:
            status = "pass" if val >= thr else "fail"
        out.append(dict(threshold=tkey, metric=mkey, op=op, limit=thr, value=val, status=status))
    return out


# ----------------------------------------------------------------------------- pure functions
def maxch_absdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel max over channels of |a - b| (uint8 HxW)."""
    d = cv2.absdiff(a, b)
    return d.max(axis=2) if d.ndim == 3 else d


def _bool(m: np.ndarray | None, shape) -> np.ndarray:
    if m is None:
        return np.zeros(shape, bool)
    return m > 0 if m.dtype != bool else m


def foreground_altered_map(inp, out, clean, fg_mask, tol: int, strict: bool = False) -> np.ndarray:
    """Boolean map of foreground pixels the pipeline altered (see module docstring)."""
    fg = _bool(fg_mask, inp.shape[:2])
    alt = fg & (maxch_absdiff(out, inp) > tol)
    if not strict:
        alt &= maxch_absdiff(out, clean) > tol
    return alt


def outside_altered_map(inp, out, board_mask, tol: int) -> np.ndarray:
    return ~_bool(board_mask, inp.shape[:2]) & (maxch_absdiff(out, inp) > tol)


def cleaned_map(out, clean, region, tol: int) -> np.ndarray:
    return _bool(region, out.shape[:2]) & (maxch_absdiff(out, clean) <= tol)


def changed_px(inp, out) -> int:
    """Number of pixels that differ in any channel (bit-exact comparison)."""
    return int(np.count_nonzero(np.any(inp != out, axis=2)))


def sq_error(out, clean, region) -> tuple[float, int]:
    """(sum of squared errors over all channels, number of channel values) inside region."""
    m = _bool(region, out.shape[:2])
    n = int(m.sum())
    if n == 0:
        return 0.0, 0
    d = out[m].astype(np.float64) - clean[m].astype(np.float64)
    return float((d * d).sum()), n * out.shape[2]


def psnr_from_mse(mse: float) -> float:
    if mse <= 0:
        return PSNR_CAP_DB
    return min(PSNR_CAP_DB, 10.0 * math.log10(255.0 ** 2 / mse))


def flicker_values(out_prev, out_cur, clean_prev, clean_cur, region) -> np.ndarray:
    """Per-pixel max_c |(out_t - out_{t-1}) - (clean_t - clean_{t-1})| in region (int array)."""
    m = _bool(region, out_cur.shape[:2])
    if not m.any():
        return np.zeros(0, np.int32)
    do = out_cur[m].astype(np.int32) - out_prev[m].astype(np.int32)
    dc = clean_cur[m].astype(np.int32) - clean_prev[m].astype(np.int32)
    return np.abs(do - dc).max(axis=1)


def percentile_from_hist(hist: np.ndarray, q: float) -> float:
    n = int(hist.sum())
    if n == 0:
        return 0.0
    c = np.cumsum(hist)
    return float(np.searchsorted(c, math.ceil(q * n)))


def stale_region(prev_board, cur_board, dilate_px: int = 3) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    pb = cv2.dilate(_bool(prev_board, prev_board.shape).astype(np.uint8), k) > 0
    cb = cv2.dilate(_bool(cur_board, cur_board.shape).astype(np.uint8), k) > 0
    return pb & ~cb


def per_object_altered(altered: np.ndarray, instances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(altered count, pixel count) per instance id (index = id)."""
    ids = instances.ravel().astype(np.int64)
    n = int(ids.max()) + 1 if ids.size else 1
    tot = np.bincount(ids, minlength=n)
    alt = np.bincount(ids, weights=altered.ravel().astype(np.float64), minlength=n)
    tot[0] = 0
    alt[0] = 0
    return alt, tot


# ----------------------------------------------------------------------------- accumulator
@dataclass
class _ShotState:
    shot_id: int
    shot_type: str
    start: int
    frames: int = 0
    lock_frame: int | None = None
    had_ads: bool = False


class MetricAccumulator:
    """Consumes (ground-truth frame, FrameResult) pairs in sequence order and summarises them."""

    def __init__(self, thresholds: dict, min_ad_px: int | None = None, stale_window: int | None = None,
                 keep_per_frame: bool = True):
        self.t = thresholds
        self.tol_fg = int(thresholds["foreground"]["changed_px_tolerance"])
        self.tol_out = int(thresholds["outside"]["changed_px_tolerance"])
        self.tol_cov = int(thresholds["coverage"]["cleaned_px_tolerance"])
        self.cov_thr = float(thresholds["coverage"]["min_cleaned_fraction"])
        self.lock_budget = int(thresholds["temporal"]["max_lock_on_frames"])
        self.min_ad_px = min_ad_px
        self.stale_window = stale_window if stale_window is not None else 2 * self.lock_budget
        self.keep_per_frame = keep_per_frame
        self.per_frame: list[dict] = []
        self.n_frames = 0
        self.fg_total = self.fg_alt = self.fg_alt_strict = 0
        self.obj_worst: dict | None = None
        self.thin_total = self.thin_alt = 0
        self.kind_total: dict[str, int] = {}
        self.kind_alt: dict[str, int] = {}
        self.out_total = self.out_alt = self.out_alt_band = self.out_total_band = 0
        self.cov_total = self.cov_ok = 0
        self.sse = 0.0
        self.sse_n = 0
        self.flick_hist = np.zeros(512, np.int64)
        self.flick_ad_hist = np.zeros(512, np.int64)
        self.shots: list[_ShotState] = []
        self.closeup_frames = 0
        self.closeup_max_changed = 0
        self.closeup_frames_changed = 0
        self.stale_frames: list[int] = []
        self.stale_checked = 0
        self.edited_frames = 0
        self.wide_frames = 0
        self.eligible_frames = 0
        self.proc_ms: list[float] = []
        self._prev: tuple | None = None
        self._prev_board_last: np.ndarray | None = None
        self._cur_board_last: np.ndarray | None = None

    # -- per frame
    def update(self, gt: SynthFrame, res, process_ms: float | None = None) -> dict:
        inp, out, clean = gt.frame_ads, res.output, gt.frame_clean
        if not isinstance(out, np.ndarray) or out.shape != inp.shape or out.dtype != np.uint8:
            raise ValueError(f"pipeline output must be uint8 {inp.shape}, got "
                             f"{getattr(out, 'dtype', type(out))} {getattr(out, 'shape', None)}")
        H, W = inp.shape[:2]
        min_ad_px = self.min_ad_px if self.min_ad_px is not None else max(32, int(0.0005 * H * W))
        self.n_frames += 1
        if process_ms is not None:
            self.proc_ms.append(float(process_ms))
        if res.edited:
            self.edited_frames += 1
        board = gt.board_mask > 0
        fg = gt.fg_mask > 0
        rec: dict[str, Any] = dict(i=gt.index, shot=gt.shot_id, type=gt.shot_type, f=gt.frame_in_shot,
                                   cut=gt.is_cut, edited=bool(res.edited), conf=float(res.confidence))

        # shot bookkeeping
        if not self.shots or self.shots[-1].shot_id != gt.shot_id:
            if self.shots:
                self._prev_board_last = self._cur_board_last
            self.shots.append(_ShotState(gt.shot_id, gt.shot_type, gt.index))
            self._prev = None
        shot = self.shots[-1]
        shot.frames += 1

        # foreground
        d_in = maxch_absdiff(out, inp)
        d_cl = maxch_absdiff(out, clean)
        alt_strict = fg & (d_in > self.tol_fg)
        alt = alt_strict & (d_cl > self.tol_fg)
        n_fg, n_alt = int(fg.sum()), int(alt.sum())
        self.fg_total += n_fg
        self.fg_alt += n_alt
        self.fg_alt_strict += int(alt_strict.sum())
        rec["fg_altered"] = n_alt / n_fg if n_fg else 0.0
        if gt.objects:
            a_cnt, t_cnt = per_object_altered(alt, gt.fg_instances)
            for oid, obj in gt.objects.items():
                if oid >= len(t_cnt) or t_cnt[oid] == 0:
                    continue
                frac = float(a_cnt[oid] / t_cnt[oid])
                self.kind_total[obj.kind] = self.kind_total.get(obj.kind, 0) + int(t_cnt[oid])
                self.kind_alt[obj.kind] = self.kind_alt.get(obj.kind, 0) + int(a_cnt[oid])
                if obj.thin:
                    self.thin_total += int(t_cnt[oid])
                    self.thin_alt += int(a_cnt[oid])
                if self.obj_worst is None or frac > self.obj_worst["fraction"]:
                    self.obj_worst = dict(fraction=frac, frame=gt.index, id=oid, kind=obj.kind,
                                          pixels=int(t_cnt[oid]), altered=int(a_cnt[oid]))

        # outside
        nb = ~board
        o_alt = nb & (d_in > self.tol_out)
        self.out_total += int(nb.sum())
        self.out_alt += int(o_alt.sum())
        band = cv2.dilate(board.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.out_total_band += int((~band).sum())
        self.out_alt_band += int((o_alt & ~band).sum())
        rec["outside_altered_px"] = int(o_alt.sum())

        # close-ups: bit-exact passthrough
        if gt.shot_type != "wide":
            self.closeup_frames += 1
            ch = changed_px(inp, out)
            self.closeup_max_changed = max(self.closeup_max_changed, ch)
            self.closeup_frames_changed += int(ch > 0)
            rec["changed_px"] = ch
        else:
            self.wide_frames += 1

        # stale geometry: first `stale_window` frames of every shot after the first
        if self._prev_board_last is not None and gt.frame_in_shot < self.stale_window:
            reg = stale_region(self._prev_board_last, board)
            n_reg = int(reg.sum())
            if n_reg > 0:
                self.stale_checked += 1
                n_ch = int((reg & (d_in > self.tol_out)).sum())
                rec["stale_px"] = n_ch
                if n_ch >= max(16, 0.2 * n_reg):
                    self.stale_frames.append(gt.index)

        # coverage / lock-on / fidelity / flicker
        vis_board = board & ~fg
        vis_ad = (gt.ad_mask > 0) & ~fg
        n_ad = int(vis_ad.sum())
        frame_cov = None
        if gt.shot_type == "wide" and n_ad >= min_ad_px:
            frame_cov = float((vis_ad & (d_cl <= self.tol_cov)).sum() / n_ad)
            shot.had_ads = True
            if shot.lock_frame is None and frame_cov >= self.cov_thr:
                shot.lock_frame = gt.frame_in_shot
        rec["coverage"] = frame_cov
        eligible = gt.shot_type == "wide" and gt.frame_in_shot >= self.lock_budget
        rec["eligible"] = eligible
        if eligible:
            self.eligible_frames += 1
            self.cov_total += n_ad
            self.cov_ok += int((vis_ad & (d_cl <= self.tol_cov)).sum())
            sse, n = sq_error(out, clean, vis_board)
            self.sse += sse
            self.sse_n += n
            rec["psnr"] = psnr_from_mse(sse / n) if n else None
            if self._prev is not None:
                p_out, p_clean, p_vis, p_ad = self._prev
                reg = vis_board & p_vis
                vals = flicker_values(p_out, out, p_clean, clean, reg)
                self.flick_hist += np.bincount(np.minimum(vals, 511), minlength=512)
                ad_reg = reg & ((gt.ad_mask > 0) | p_ad)
                vals_ad = flicker_values(p_out, out, p_clean, clean, ad_reg)
                self.flick_ad_hist += np.bincount(np.minimum(vals_ad, 511), minlength=512)
                rec["flicker_mean"] = float(vals.mean()) if vals.size else 0.0
            self._prev = (out.copy(), clean, vis_board, gt.ad_mask > 0)
        else:
            self._prev = None
        self._cur_board_last = board
        if self.keep_per_frame:
            self.per_frame.append(rec)
        return rec

    # -- summary
    def summary(self) -> dict[str, Any]:
        s: dict[str, Any] = {}
        s["frames"] = self.n_frames
        s["wide_frames"] = self.wide_frames
        s["eligible_frames"] = self.eligible_frames
        s["closeup_frames"] = self.closeup_frames
        s["edited_frames"] = self.edited_frames
        s["foreground.altered_fraction"] = self.fg_alt / self.fg_total if self.fg_total else None
        s["foreground.altered_fraction_strict"] = self.fg_alt_strict / self.fg_total if self.fg_total else None
        s["foreground.max_object_altered_fraction"] = self.obj_worst["fraction"] if self.obj_worst else None
        s["foreground.worst_object"] = self.obj_worst
        s["foreground.thin_object_retained"] = 1 - self.thin_alt / self.thin_total if self.thin_total else None
        s["foreground.altered_fraction_by_kind"] = {
            k: self.kind_alt.get(k, 0) / v for k, v in sorted(self.kind_total.items()) if v}
        s["outside.altered_fraction"] = self.out_alt / self.out_total if self.out_total else None
        s["outside.altered_fraction_excl_2px_band"] = (
            self.out_alt_band / self.out_total_band if self.out_total_band else None)
        s["coverage.cleaned_fraction"] = self.cov_ok / self.cov_total if self.cov_total else None
        s["coverage.visible_ad_px"] = self.cov_total
        s["board_fidelity.psnr_db"] = psnr_from_mse(self.sse / self.sse_n) if self.sse_n else None
        n_fl = int(self.flick_hist.sum())
        if n_fl:
            vals = np.arange(512)
            s["temporal.mean_flicker"] = float((self.flick_hist * vals).sum() / n_fl)
            s["temporal.p99_flicker"] = percentile_from_hist(self.flick_hist, 0.99)
        else:
            s["temporal.mean_flicker"] = s["temporal.p99_flicker"] = None
        n_fa = int(self.flick_ad_hist.sum())
        s["temporal.mean_flicker_ad_region"] = (
            float((self.flick_ad_hist * np.arange(512)).sum() / n_fa) if n_fa else None)
        s["temporal.p99_flicker_ad_region"] = percentile_from_hist(self.flick_ad_hist, 0.99) if n_fa else None
        locks = []
        never = []
        for sh in self.shots:
            if sh.shot_type != "wide" or not sh.had_ads:
                continue
            if sh.lock_frame is None:
                never.append(sh.shot_id)
                locks.append(sh.frames)
            else:
                locks.append(sh.lock_frame)
        s["temporal.max_lock_on_frames"] = max(locks) if locks else None
        s["temporal.lock_on_frames_per_shot"] = {
            sh.shot_id: (sh.lock_frame if sh.lock_frame is not None else None)
            for sh in self.shots if sh.shot_type == "wide" and sh.had_ads}
        s["temporal.never_locked_shots"] = never
        s["fallback.non_rink_max_changed_px"] = self.closeup_max_changed if self.closeup_frames else None
        s["fallback.non_rink_frames_changed"] = self.closeup_frames_changed if self.closeup_frames else None
        s["fallback.stale_geometry_frames"] = len(self.stale_frames) if len(self.shots) > 1 else None
        s["fallback.stale_geometry_frames_checked"] = self.stale_checked
        s["fallback.stale_geometry_frame_indices"] = self.stale_frames
        if self.proc_ms:
            a = np.array(self.proc_ms)
            s["timing.process_ms_mean"] = float(a.mean())
            s["timing.process_ms_p95"] = float(np.percentile(a, 95))
            s["timing.process_ms_max"] = float(a.max())
        return s
