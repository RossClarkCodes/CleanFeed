"""Acceptance: the production pipeline must meet every threshold in acceptance.toml on synthetic
broadcasts with exact ground truth (480x270, CPU).

The pipeline under test is ``cleanfeed.pipeline:build_default``. If it cannot be imported or
built, every test here FAILS (it is never skipped). Each (scenario, threshold) pair is its own
test so a failure names exactly what broke; the JSON report of every run is written to
``out/acceptance/<scenario>.json`` for review.

Metric definitions: ``cleanfeed_eval.metrics`` module docstring.
"""

from __future__ import annotations

import functools
import importlib
from pathlib import Path

import pytest

from cleanfeed_eval.evaluate import format_table, run_evaluation, write_report
from cleanfeed_eval.metrics import CHECKS, REPO_ROOT, load_thresholds
from cleanfeed_eval.synth import SyntheticBroadcast

THRESHOLDS = load_thresholds()
SIZE = (480, 270)
SEED = 0
# scenario -> frames. "mixed" covers cuts, close-ups, zoom, fast pans, animated ads and ad
# rotation; the others add stress where failures are most likely.
RUNS = {
    "mixed": 300,
    "board_battle": 60,
    "white_jerseys": 60,
    "thin_objects": 60,
    "fast_pan": 60,
}
# Fallback thresholds need cuts and non-rink shots; only scenarios that contain them check them.
WITH_CUTS = {"mixed"}
CASES = [(sc, c[0]) for sc in RUNS for c in CHECKS if not c[0].startswith("fallback.") or sc in WITH_CUTS]
PIPELINE = "cleanfeed.pipeline:build_default"
REPORT_DIR = REPO_ROOT / "out" / "acceptance"


def _build_pipeline():
    module, _, attr = PIPELINE.partition(":")
    try:
        factory = getattr(importlib.import_module(module), attr)
    except Exception as e:  # noqa: BLE001 - any import problem must fail loudly, not skip
        pytest.fail(f"production pipeline {PIPELINE} cannot be imported ({type(e).__name__}: {e}). "
                    "The acceptance suite requires it; it is a failure, not a skip.", pytrace=False)
    try:
        return factory()
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"{PIPELINE}() raised {type(e).__name__}: {e}", pytrace=False)


@functools.cache
def _report(scenario: str) -> dict:
    pipe = _build_pipeline()
    seq = SyntheticBroadcast(scenario, SIZE, RUNS[scenario], SEED)
    meta = dict(pipeline=PIPELINE, scenario=scenario, size=f"{SIZE[0]}x{SIZE[1]}", seed=SEED, n_frames=len(seq))
    rep = run_evaluation(pipe, seq, THRESHOLDS, meta=meta)
    write_report(rep, Path(REPORT_DIR) / f"{scenario}.json")
    print("\n" + format_table(rep))
    return rep


def test_production_pipeline_importable():
    pipe = _build_pipeline()
    assert hasattr(pipe, "process") and hasattr(pipe, "reset")


@pytest.mark.parametrize(("scenario", "threshold"), CASES, ids=[f"{s}-{t}" for s, t in CASES])
def test_threshold(scenario, threshold):
    rep = _report(scenario)
    check = next(c for c in rep["checks"] if c["threshold"] == threshold)
    assert check["status"] != "n/a", f"[{scenario}] {check['metric']} was not measurable (harness/generator bug)"
    detail = ""
    s = rep["summary"]
    if threshold.startswith("foreground") and s.get("foreground.worst_object"):
        detail = f" worst object: {s['foreground.worst_object']}"
    elif threshold == "temporal.max_lock_on_frames":
        detail = f" per shot: {s['temporal.lock_on_frames_per_shot']}"
    elif threshold == "fallback.max_stale_geometry_frames":
        detail = f" frames: {s['fallback.stale_geometry_frame_indices']}"
    assert check["status"] == "pass", (
        f"[{scenario}] {check['metric']} = {check['value']} violates {threshold} {check['op']} {check['limit']}."
        f"{detail} Report: out/acceptance/{scenario}.json")


def test_every_scenario_measured_the_core_metrics():
    """Guard against a silently vacuous run (e.g. no ads visible, no eligible frames)."""
    for scenario in RUNS:
        s = _report(scenario)["summary"]
        assert s["frames"] == RUNS[scenario]
        assert s["coverage.visible_ad_px"] > 0, scenario
        assert s["foreground.altered_fraction"] is not None, scenario
    mixed = _report("mixed")["summary"]
    assert mixed["closeup_frames"] > 0 and mixed["fallback.stale_geometry_frames"] is not None
