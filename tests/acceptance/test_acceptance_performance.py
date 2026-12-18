"""Acceptance: ``[performance]`` frame-time thresholds at the target resolution on an NVIDIA GPU.

Marked ``gpu``: excluded from CPU-only CI (``-m "not gpu"``) and skipped when no CUDA device is
visible. Only the per-frame processing time of ``pipeline.process`` on pre-generated frames is
measured here (decode/encode, added latency, VRAM and A/V offset need the real video path and
belong in ``bench/``; they are reported as not measured by this test).
"""

from __future__ import annotations

import shutil
import subprocess
import time

import numpy as np
import pytest

from cleanfeed_eval.metrics import load_thresholds
from cleanfeed_eval.synth import SyntheticBroadcast

PIPELINE = "cleanfeed.pipeline:build_default"


def _has_cuda() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        return subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=10).stdout.strip() != ""
    except (OSError, subprocess.SubprocessError):
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="no NVIDIA GPU / CUDA device visible")
def test_frame_time_at_target_resolution():
    perf = load_thresholds()["performance"]
    w, h = perf["target_resolution"]
    from cleanfeed.pipeline import build_default

    frames = [f.frame_ads for f in SyntheticBroadcast("mixed", (w, h), 240, seed=0)]
    pipe = build_default()
    pipe.reset()
    for f in frames[:20]:  # warm-up (kernel compilation, allocations)
        pipe.process(f.copy())
    pipe.reset()
    ms = []
    for f in frames:
        x = f.copy()
        t = time.perf_counter()
        pipe.process(x)
        ms.append((time.perf_counter() - t) * 1000)
    p95 = float(np.percentile(ms, 95))
    fps = 1000.0 / float(np.mean(ms))
    assert p95 <= perf["p95_frame_ms"], f"p95 frame time {p95:.2f} ms > {perf['p95_frame_ms']} ms"
    assert fps >= perf["target_fps"], f"mean throughput {fps:.1f} fps < {perf['target_fps']} fps"
