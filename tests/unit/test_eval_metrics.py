"""Metric functions and the accumulator give known answers on hand-built cases."""

from __future__ import annotations

import numpy as np
import pytest

from cleanfeed.api import FrameResult
from cleanfeed_eval.metrics import (
    CHECKS,
    PSNR_CAP_DB,
    MetricAccumulator,
    changed_px,
    cleaned_map,
    evaluate_checks,
    flicker_values,
    foreground_altered_map,
    load_thresholds,
    maxch_absdiff,
    outside_altered_map,
    per_object_altered,
    percentile_from_hist,
    psnr_from_mse,
    sq_error,
    stale_region,
)
from cleanfeed_eval.synth import FgObject, SynthFrame

THR = load_thresholds()
H, W = 30, 40


def img(v=200):
    return np.full((H, W, 3), v, np.uint8)


def mask(*slices):
    m = np.zeros((H, W), np.uint8)
    for s in slices:
        m[s] = 255
    return m


def test_thresholds_cover_every_check():
    for tkey, _, _ in CHECKS:
        sec, key = tkey.split(".")
        assert key in THR[sec], tkey


def test_maxch_absdiff_is_max_over_channels():
    a, b = img(100), img(100)
    b[0, 0] = (100, 90, 130)
    d = maxch_absdiff(a, b)
    assert d[0, 0] == 30 and d.sum() == 30


def test_foreground_altered_untouched_or_ideal_is_ok():
    inp, clean = img(100), img(100)
    fg = mask((slice(0, 2), slice(0, 2)))
    clean[0, 0] = 180  # semi-transparent fg over an ad: ideal output differs from input
    out = inp.copy()
    out[0, 0] = 180    # equals the ideal composite -> not altered
    out[1, 1] = 160    # equals neither -> altered
    out[0, 1] = 104    # within tolerance 6 -> not altered
    out[5, 5] = 0      # not foreground -> not counted here
    alt = foreground_altered_map(inp, out, clean, fg, tol=6)
    assert alt.sum() == 1 and alt[1, 1]
    strict = foreground_altered_map(inp, out, clean, fg, tol=6, strict=True)
    assert strict.sum() == 2 and strict[0, 0] and strict[1, 1]


def test_outside_altered_and_tolerance():
    inp = img(50)
    out = inp.copy()
    board = mask((slice(10, 20), slice(None)))
    out[0, 0] = 52   # within tol 2
    out[0, 1] = 53   # altered
    out[12, 3] = 0   # inside the board: not counted
    alt = outside_altered_map(inp, out, board, tol=2)
    assert alt.sum() == 1 and alt[0, 1]


def test_cleaned_map_and_changed_px():
    clean, out = img(220), img(220)
    out[0, 0] = 196  # diff 24 -> cleaned
    out[0, 1] = 195  # diff 25 -> not cleaned
    region = mask((slice(0, 1), slice(0, 2)))
    cm = cleaned_map(out, clean, region, tol=24)
    assert cm[0, 0] and not cm[0, 1]
    assert changed_px(clean, out) == 2
    out2 = clean.copy()
    out2[3, 3, 2] ^= 1
    assert changed_px(clean, out2) == 1


def test_psnr():
    assert psnr_from_mse(0.0) == PSNR_CAP_DB
    assert psnr_from_mse(255.0 ** 2 / 1000.0) == pytest.approx(30.0)
    out, clean = img(100), img(110)
    sse, n = sq_error(out, clean, mask((slice(0, 2), slice(0, 5))))
    assert n == 30 and sse == pytest.approx(3000.0)


def test_flicker_and_percentile():
    c0, c1 = img(100), img(100)
    c1[:, :20] = 120  # the true board brightens (camera motion) on the left half
    o0 = c0.copy()
    o1 = c1.copy()
    o1[0, 30] = 110   # spurious change of 10 on one pixel
    region = np.ones((H, W), bool)
    v = flicker_values(o0, o1, c0, c1, region)
    assert v.size == H * W and v.max() == 10 and v.sum() == 10
    hist = np.bincount(v, minlength=512)
    assert percentile_from_hist(hist, 0.99) == 0
    hist2 = np.zeros(512, np.int64)
    hist2[[1, 2, 3, 4]] = 25
    assert percentile_from_hist(hist2, 0.99) == 4
    assert percentile_from_hist(hist2, 0.5) == 2


def test_stale_region_and_per_object():
    prev = mask((slice(5, 10), slice(None)))
    cur = mask((slice(20, 25), slice(None)))
    reg = stale_region(prev, cur, dilate_px=1)
    assert reg[7].all() and not reg[22].any()
    inst = np.zeros((H, W), np.uint16)
    inst[0, :4] = 3
    inst[1, :2] = 7
    alt = np.zeros((H, W), bool)
    alt[0, 0] = True
    a, t = per_object_altered(alt, inst)
    assert t[3] == 4 and a[3] == 1 and t[7] == 2 and a[7] == 0 and t[0] == 0


# ----------------------------------------------------------------------------- accumulator on hand-built frames
def gt_frame(i, shot, f, kind="wide", ads_val=30, board=None, ad=None, fg=None, objects=None, inst=None):
    clean = img(220)
    ads = clean.copy()
    board = mask((slice(10, 20), slice(None))) if board is None and kind == "wide" else (
        board if board is not None else np.zeros((H, W), np.uint8))
    ad = mask((slice(12, 18), slice(5, 35))) if ad is None and kind == "wide" else (
        ad if ad is not None else np.zeros((H, W), np.uint8))
    ads[ad > 0] = ads_val
    fg = np.zeros((H, W), np.uint8) if fg is None else fg
    return SynthFrame(index=i, frame_ads=ads, frame_clean=clean, board_mask=board, ad_mask=ad, fg_mask=fg,
                      fg_alpha=(fg > 0).astype(np.float32), fg_instances=inst if inst is not None else np.zeros(
                          (H, W), np.uint16), objects=objects or {}, shot_id=shot,
                      shot_type="wide" if kind == "wide" else "closeup", is_cut=(f == 0 and shot > 0),
                      frame_in_shot=f, homography=None)


def run(frames_and_outputs):
    acc = MetricAccumulator(THR, min_ad_px=10)
    for gt, out in frames_and_outputs:
        acc.update(gt, FrameResult(output=out, edited=not np.array_equal(out, gt.frame_ads), confidence=1.0))
    return acc.summary()


def test_lock_on_counts_frames_from_shot_start():
    seq = []
    i = 0
    for shot, lock_at in ((0, 3), (1, 0), (2, None)):
        for f in range(10):
            gt = gt_frame(i, shot, f)
            locked = lock_at is not None and f >= lock_at
            seq.append((gt, gt.frame_clean.copy() if locked else gt.frame_ads.copy()))
            i += 1
    s = run(seq)
    assert s["temporal.lock_on_frames_per_shot"] == {0: 3, 1: 0, 2: None}
    assert s["temporal.never_locked_shots"] == [2]
    assert s["temporal.max_lock_on_frames"] == 10  # never-locked shot scores its length
    # coverage is pooled on eligible frames only (frame_in_shot >= 6): shots 0, 1 clean, shot 2 not
    assert s["coverage.cleaned_fraction"] == pytest.approx(2 / 3)
    assert s["eligible_frames"] == 12


def test_closeup_bit_exact_and_stale_geometry():
    seq = []
    for f in range(8):
        gt = gt_frame(f, 0, f)
        seq.append((gt, gt.frame_clean.copy()))
    prev_board = seq[-1][0].board_mask
    for f in range(5):
        gt = gt_frame(8 + f, 1, f, kind="closeup")
        out = gt.frame_ads.copy()
        if f < 2:  # keeps editing where the previous shot's board was
            out[prev_board > 0] = 255
        seq.append((gt, out))
    s = run(seq)
    assert s["fallback.non_rink_max_changed_px"] == 10 * W
    assert s["fallback.non_rink_frames_changed"] == 2
    assert s["fallback.stale_geometry_frames"] == 2
    assert s["fallback.stale_geometry_frame_indices"] == [8, 9]
    checks = {c["threshold"]: c["status"] for c in evaluate_checks(s, THR)}
    assert checks["fallback.non_rink_max_changed_px"] == "fail"
    assert checks["fallback.max_stale_geometry_frames"] == "fail"
    assert checks["outside.max_altered_fraction"] == "fail"


def test_per_object_and_thin_metrics():
    fg = mask((slice(10, 20), slice(0, 4)), (slice(10, 20), slice(20, 22)))
    inst = np.zeros((H, W), np.uint16)
    inst[10:20, 0:4] = 1
    inst[10:20, 20:22] = 2
    objects = {1: FgObject(1, "player", False), 2: FgObject(2, "stick", True)}
    gt = gt_frame(0, 0, 0, fg=fg, inst=inst, objects=objects)
    out = gt.frame_clean.copy()
    out[10:12, 20:22] = 0  # destroy 4 of the stick's 20 pixels
    s = run([(gt, out)])
    assert s["foreground.max_object_altered_fraction"] == pytest.approx(0.2)
    assert s["foreground.worst_object"]["kind"] == "stick"
    assert s["foreground.thin_object_retained"] == pytest.approx(0.8)
    assert s["foreground.altered_fraction"] == pytest.approx(4 / 60)
    assert s["foreground.altered_fraction_by_kind"] == {"player": 0.0, "stick": 0.2}


def test_evaluate_checks_na_and_directions():
    s = {m: None for _, m, _ in CHECKS}
    assert all(c["status"] == "n/a" for c in evaluate_checks(s, THR))
    s["coverage.cleaned_fraction"] = 0.5
    s["foreground.altered_fraction"] = 0.0
    st = {c["threshold"]: c["status"] for c in evaluate_checks(s, THR)}
    assert st["coverage.min_cleaned_fraction"] == "fail"
    assert st["foreground.max_altered_fraction"] == "pass"


def test_output_contract_violations_raise():
    gt = gt_frame(0, 0, 0)
    acc = MetricAccumulator(THR)
    with pytest.raises(ValueError):
        acc.update(gt, FrameResult(output=gt.frame_ads[:, :10], edited=True, confidence=1.0))
    with pytest.raises(ValueError):
        acc.update(gt, FrameResult(output=gt.frame_ads.astype(np.float32), edited=True, confidence=1.0))
