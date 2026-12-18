"""The judge can pass and can fail: oracle passes every threshold, Passthrough passes the safety
thresholds and fails coverage, and each deliberately broken pipeline fails what it breaks.
Also covers the CLI and the real-footage scorer on a synthetic annotated clip."""

from __future__ import annotations

import functools
import json

import cv2
import numpy as np
import pytest

from cleanfeed.api import Passthrough
from cleanfeed_eval import annotated
from cleanfeed_eval.evaluate import format_table, load_pipeline, main, run_evaluation
from cleanfeed_eval.metrics import load_thresholds
from cleanfeed_eval.synth import SyntheticBroadcast
from tests.helpers.pipelines import BROKEN, ConservativeOraclePipeline, OraclePipeline

THR = load_thresholds()
SIZE = (320, 180)
N = 200


@functools.cache
def mixed_frames():
    return SyntheticBroadcast("mixed", SIZE, N, seed=1).frames()


def statuses(report):
    return {c["threshold"]: c["status"] for c in report["checks"]}


def test_mixed_sequence_exercises_every_check():
    frames = mixed_frames()
    assert {f.shot_type for f in frames} == {"wide", "closeup"}
    assert sum(f.is_cut for f in frames) >= 8


@pytest.mark.parametrize("cls", [OraclePipeline, ConservativeOraclePipeline], ids=lambda c: c.name)
def test_oracles_pass_everything(cls):
    frames = mixed_frames()
    rep = run_evaluation(cls(frames), frames, THR)
    st = statuses(rep)
    assert all(v == "pass" for v in st.values()), st
    s = rep["summary"]
    assert s["foreground.altered_fraction"] == 0.0
    assert s["outside.altered_fraction"] == 0.0
    assert s["coverage.cleaned_fraction"] == 1.0
    assert s["fallback.non_rink_max_changed_px"] == 0
    assert rep["passed"]


def test_passthrough_is_safe_but_removes_nothing():
    frames = mixed_frames()
    rep = run_evaluation(Passthrough(), frames, THR)
    st = statuses(rep)
    for k in ("foreground.max_altered_fraction", "foreground.max_altered_fraction_per_object",
              "foreground.thin_object_min_retained", "outside.max_altered_fraction",
              "fallback.non_rink_max_changed_px", "fallback.max_stale_geometry_frames"):
        assert st[k] == "pass", k
    assert st["coverage.min_cleaned_fraction"] == "fail"
    assert rep["summary"]["coverage.cleaned_fraction"] < 0.2
    assert not rep["passed"]


@pytest.mark.parametrize("cls", list(BROKEN), ids=lambda c: c.name)
def test_broken_pipelines_fail_what_they_break(cls):
    frames = mixed_frames()
    rep = run_evaluation(cls(frames), frames, THR, keep_per_frame=False)
    failed = {k for k, v in statuses(rep).items() if v == "fail"}
    assert BROKEN[cls] <= failed, (cls.name, failed)


def test_load_pipeline_variants():
    assert isinstance(load_pipeline("cleanfeed.api:Passthrough"), Passthrough)
    with pytest.raises(ValueError):
        load_pipeline("cleanfeed.api.Passthrough")
    with pytest.raises(AttributeError):
        load_pipeline("cleanfeed.api:Nope")


def test_cli_writes_json_and_video(tmp_path, capsys):
    out = tmp_path / "r.json"
    vid = tmp_path / "r.mp4"
    rc = main(["--pipeline", "cleanfeed.api:Passthrough", "--scenario", "cuts", "--size", "160x90",
               "--frames", "90", "--out", str(out), "--save-video", str(vid)])
    assert rc == 1  # passthrough fails coverage
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["meta"]["scenario"] == "cuts" and rep["summary"]["frames"] == 90
    assert len(rep["per_frame"]) == 90
    assert "coverage.min_cleaned_fraction" in rep["failed"]
    v = rep["meta"]["video"]
    cap = cv2.VideoCapture(v)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 90
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
    cap.release()
    txt = capsys.readouterr().out
    assert "RESULT: FAIL" in txt and "coverage.min_cleaned_fraction" in txt
    assert "RESULT" in format_table(rep)


def test_cli_bad_pipeline_exit_code(capsys):
    assert main(["--pipeline", "no.such.module:x", "--frames", "5"]) == 2
    assert "error" in capsys.readouterr().err


# ----------------------------------------------------------------------------- real-footage scorer
def _write_clip(root, frames, every=5):
    clip = root / "clipA"
    (clip / "frames").mkdir(parents=True)
    (clip / "labels").mkdir()
    for f in frames:
        cv2.imwrite(str(clip / "frames" / f"{f.index:06d}.png"), f.frame_ads)
        if f.index % every == 0:
            # a human label marks pixels that are mostly foreground
            fg = ((f.fg_alpha > 0.5) * 255).astype(np.uint8)
            for k, m in (("board", f.board_mask), ("ad", f.ad_mask), ("fg", fg)):
                cv2.imwrite(str(clip / "labels" / f"{f.index:06d}_{k}.png"), m)
    return clip


def test_annotated_scorer_on_synthetic_clip(tmp_path):
    frames = SyntheticBroadcast("slow_pan", SIZE, 30, seed=2).frames()
    _write_clip(tmp_path, frames)
    clips = annotated.discover_clips(tmp_path)
    assert [c.name for c in clips] == ["clipA"]
    assert len(annotated.load_labels(clips[0])) == 6
    # Without a clean plate the only provably safe output keeps every foreground pixel as input.
    good = annotated.evaluate_clip(ConservativeOraclePipeline(frames), clips[0], THR)
    assert good["annotated_frames"] == 6
    st = {c["threshold"]: c["status"] for c in good["checks"]}
    assert all(v == "pass" for v in st.values()), good
    assert good["foreground_altered_fraction"] == 0.0
    # A perfect re-composite changes motion-blurred / soft foreground over ads, which a
    # binary label cannot distinguish from damage: the strict real-footage metric flags it.
    full = annotated.evaluate_clip(OraclePipeline(frames), clips[0], THR)
    assert full["foreground_altered_fraction_strict"] > full["foreground_altered_fraction"] > 0
    bad = annotated.evaluate_clip(Passthrough(), clips[0], THR)
    st = {c["threshold"]: c["status"] for c in bad["checks"]}
    assert st["real_footage.min_cleaned_fraction"] == "fail"
    assert st["real_footage.min_board_iou"] == "fail"  # Passthrough reports no board
    assert st["real_footage.max_foreground_altered_fraction"] == "pass"


def test_annotated_discover_absent_root(tmp_path):
    assert annotated.discover_clips(tmp_path / "missing") == []


def test_board_reference_interpolates_columns():
    inp = np.zeros((10, 6, 3), np.uint8)
    inp[:, :3] = 200
    inp[:, 3:] = 220
    board = np.ones((10, 6), bool)
    ad = np.zeros((10, 6), bool)
    ad[:, 1:5] = True
    ref = annotated.board_reference(inp, board, ad, np.zeros_like(ad))
    assert ref[0, 0] == 200 and ref[5, 0] == 220 and 200 < ref[2, 0] < 220
