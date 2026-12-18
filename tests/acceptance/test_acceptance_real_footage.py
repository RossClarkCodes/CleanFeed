"""Acceptance on hand-annotated real broadcast frames (``[real_footage]`` in acceptance.toml).

Skips (with the reason) when ``data/footage/annotated/`` is absent or holds no clips: footage is
never committed, so CI cannot run this. Layout and metric definitions:
``cleanfeed_eval.annotated``. Held-out clips are scored like any other clip but must never be
used for tuning.
"""

from __future__ import annotations

import importlib

import pytest

from cleanfeed_eval.annotated import DEFAULT_ROOT, discover_clips, evaluate_clip
from cleanfeed_eval.metrics import load_thresholds

CLIPS = discover_clips(DEFAULT_ROOT)
PIPELINE = "cleanfeed.pipeline:build_default"

pytestmark = pytest.mark.skipif(
    not CLIPS,
    reason=f"no annotated real footage under {DEFAULT_ROOT} (expected <clip>/frames|video + <clip>/labels); "
           "real-footage thresholds are unmeasured",
)


@pytest.mark.parametrize("clip", CLIPS, ids=[c.name for c in CLIPS])
def test_real_footage_thresholds(clip):
    module, _, attr = PIPELINE.partition(":")
    try:
        pipe = getattr(importlib.import_module(module), attr)()
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"production pipeline {PIPELINE} unavailable: {type(e).__name__}: {e}", pytrace=False)
    res = evaluate_clip(pipe, clip, load_thresholds())
    assert res["annotated_frames"] > 0, f"{clip.name}: no frame has board/ad/fg labels"
    bad = [c for c in res["checks"] if c["status"] != "pass"]
    assert not bad, f"{clip.name}: " + "; ".join(
        f"{c['threshold']} value={c['value']} {c['op']} {c['limit']} ({c['status']})" for c in bad)
