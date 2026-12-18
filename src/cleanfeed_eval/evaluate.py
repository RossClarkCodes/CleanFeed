"""Run a pipeline on a synthetic scenario and score it against acceptance.toml.

    python -m cleanfeed_eval.evaluate --pipeline cleanfeed.api:Passthrough --scenario mixed \
        --size 640x360 --frames 300 --out out/eval/passthrough.json --save-video out/eval/passthrough.mp4

``--pipeline`` is ``module:attr`` where attr is a Pipeline class, a zero-argument factory, or a
pipeline instance. Writes a machine-readable JSON report (metrics, per-threshold pass/fail,
per-frame records) and prints a human-readable table. Exit code: 0 if every applicable
threshold passes, 1 otherwise (2 on usage/import errors).

The optional video is a 2x2 review grid: input | output / changed pixels |out-in| (x8,
heatmap) | error vs ground truth |out-clean| (x8, heatmap) with foreground outlined in green.
CPU timings in the report are CPU-only wall-clock times of ``pipeline.process`` and are not a
performance benchmark.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cleanfeed_eval.metrics import MetricAccumulator, evaluate_checks, load_thresholds, maxch_absdiff
from cleanfeed_eval.synth import GENERATOR_VERSION, SyntheticBroadcast, SynthFrame, parse_size, scenario_names


def load_pipeline(spec: str):
    """Instantiate ``module:attr`` (class, zero-arg factory or instance)."""
    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f"--pipeline must look like 'package.module:attr', got {spec!r}")
    obj = getattr(importlib.import_module(module), attr)
    if hasattr(obj, "process") and not isinstance(obj, type):
        return obj
    pipe = obj()
    if not hasattr(pipe, "process"):
        raise TypeError(f"{spec} did not produce an object with a process() method")
    return pipe


class _ReviewVideo:
    def __init__(self, path: Path, size: tuple[int, int], fps: float):
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        self.path = path
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (2 * w, 2 * h))
        if not self.writer.isOpened():
            self.path = path.with_suffix(".avi")
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (2 * w, 2 * h))
        if not self.writer.isOpened():
            raise RuntimeError(f"cannot open video writer for {path}")

    @staticmethod
    def _heat(d: np.ndarray) -> np.ndarray:
        amp = np.clip(d.astype(np.int32) * 8, 0, 255).astype(np.uint8)
        hm = cv2.applyColorMap(amp, cv2.COLORMAP_JET)
        hm[d == 0] = 0
        return hm

    @staticmethod
    def _label(img: np.ndarray, text: str) -> None:
        s = max(0.35, img.shape[0] / 720)
        cv2.putText(img, text, (6, int(18 * s * 1.4)), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (6, int(18 * s * 1.4)), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 1,
                    cv2.LINE_AA)

    def write(self, gt: SynthFrame, out: np.ndarray, rec: dict) -> None:
        a = gt.frame_ads.copy()
        b = out.copy()
        c = self._heat(maxch_absdiff(out, gt.frame_ads))
        d = self._heat(maxch_absdiff(out, gt.frame_clean))
        cnts, _ = cv2.findContours(gt.fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(d, cnts, -1, (0, 255, 0), 1)
        cov = rec.get("coverage")
        self._label(a, f"input  #{gt.index} shot {gt.shot_id} {gt.shot_type}{' CUT' if gt.is_cut else ''}")
        self._label(b, f"output  edited={rec['edited']} conf={rec['conf']:.2f}")
        self._label(c, "changed |out-in| x8")
        self._label(d, "error |out-clean| x8" + (f"  cov={cov:.3f}" if cov is not None else ""))
        self.writer.write(np.vstack([np.hstack([a, b]), np.hstack([c, d])]))

    def close(self) -> None:
        self.writer.release()


def run_evaluation(pipeline, frames: Iterable[SynthFrame], thresholds: dict, *, video_path: str | Path | None = None,
                   fps: float = 30.0, meta: dict | None = None, keep_per_frame: bool = True) -> dict[str, Any]:
    """Feed every frame to ``pipeline`` (a copy, so in-place edits cannot corrupt ground truth),
    accumulate metrics, return the report dict."""
    acc = MetricAccumulator(thresholds, keep_per_frame=keep_per_frame)
    video = None
    if hasattr(pipeline, "reset"):
        pipeline.reset()
    t0 = time.perf_counter()
    gen_s = 0.0
    it = iter(frames)
    while True:
        tg = time.perf_counter()
        try:
            gt = next(it)
        except StopIteration:
            break
        gen_s += time.perf_counter() - tg
        if video is None and video_path is not None:
            video = _ReviewVideo(Path(video_path), (gt.frame_ads.shape[1], gt.frame_ads.shape[0]), fps)
        tp = time.perf_counter()
        res = pipeline.process(gt.frame_ads.copy())
        ms = (time.perf_counter() - tp) * 1000
        rec = acc.update(gt, res, ms)
        if video is not None:
            video.write(gt, res.output, rec)
    if video is not None:
        video.close()
    summary = acc.summary()
    checks = evaluate_checks(summary, thresholds)
    report = dict(
        meta=dict(meta or {}, generator_version=GENERATOR_VERSION, python=platform.python_version(),
                  opencv=cv2.__version__, numpy=np.__version__, machine=platform.machine(),
                  timing_note="CPU-only wall clock of pipeline.process; not a GPU benchmark",
                  wall_s=time.perf_counter() - t0, generation_s=gen_s,
                  video=str(video.path) if video is not None else None),
        summary=summary,
        checks=checks,
        passed=all(c["status"] != "fail" for c in checks),
        failed=[c["threshold"] for c in checks if c["status"] == "fail"],
        per_frame=acc.per_frame if keep_per_frame else [],
    )
    return report


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 0.01 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.4f}"
    return str(v)


def format_table(report: dict) -> str:
    m = report["meta"]
    lines = [f"CleanFeed evaluation: pipeline={m.get('pipeline')} scenario={m.get('scenario')} "
             f"size={m.get('size')} frames={report['summary']['frames']} seed={m.get('seed')}",
             f"{'threshold':46s} {'op':2s} {'limit':>10s} {'value':>12s}  status",
             "-" * 82]
    for c in report["checks"]:
        lines.append(f"{c['threshold']:46s} {c['op']:2s} {_fmt(c['limit']):>10s} {_fmt(c['value']):>12s}  "
                     f"{c['status'].upper()}")
    s = report["summary"]
    lines.append("-" * 82)
    for k in ("foreground.altered_fraction_strict", "outside.altered_fraction_excl_2px_band",
              "temporal.mean_flicker_ad_region", "temporal.p99_flicker_ad_region", "temporal.never_locked_shots",
              "fallback.stale_geometry_frame_indices", "edited_frames", "eligible_frames",
              "timing.process_ms_mean", "timing.process_ms_p95"):
        if k in s:
            lines.append(f"  info {k:44s} {_fmt(s[k])}")
    if s.get("foreground.worst_object"):
        w = s["foreground.worst_object"]
        lines.append(f"  info worst object: {w['kind']} id={w['id']} frame={w['frame']} "
                     f"altered {w['altered']}/{w['pixels']} px")
    lines.append("RESULT: " + ("PASS" if report["passed"] else "FAIL (" + ", ".join(report["failed"]) + ")"))
    return "\n".join(lines)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_report(report: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=1, default=_json_default), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cleanfeed_eval.evaluate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--pipeline", required=True, help="module:attr, e.g. cleanfeed.pipeline:build_default")
    ap.add_argument("--scenario", default="mixed", choices=scenario_names())
    ap.add_argument("--size", default="640x360", help="WxH, e.g. 480x270, 640x360, 1920x1080")
    ap.add_argument("--frames", type=int, default=None, help="number of frames (default: scenario length)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thresholds", default=None, help="acceptance.toml path (default: repo root)")
    ap.add_argument("--out", default=None, help="JSON report path")
    ap.add_argument("--save-video", default=None, help="side-by-side review video path (.mp4)")
    ap.add_argument("--fps", type=float, default=30.0, help="review video frame rate")
    ap.add_argument("--no-per-frame", action="store_true", help="omit per-frame records from the JSON")
    a = ap.parse_args(argv)
    try:
        size = parse_size(a.size)
        thresholds = load_thresholds(a.thresholds)
        pipe = load_pipeline(a.pipeline)
    except Exception as e:  # noqa: BLE001 - report any import/usage failure clearly
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    seq = SyntheticBroadcast(a.scenario, size, a.frames, a.seed)
    meta = dict(pipeline=a.pipeline, scenario=a.scenario, size=f"{size[0]}x{size[1]}", seed=a.seed,
                n_frames=len(seq), thresholds=str(a.thresholds or "acceptance.toml"))
    report = run_evaluation(pipe, seq, thresholds, video_path=a.save_video, fps=a.fps, meta=meta,
                            keep_per_frame=not a.no_per_frame)
    print(format_table(report))
    if a.out:
        write_report(report, a.out)
        print(f"report: {a.out}")
    if report["meta"]["video"]:
        print(f"video:  {report['meta']['video']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
