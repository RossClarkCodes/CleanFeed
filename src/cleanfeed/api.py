"""Engine contract shared by every pipeline, the app, the benchmarks and the evaluation harness.

A pipeline is stateful (it tracks across frames). Frames are 8-bit BGR numpy arrays (H, W, 3).
Masks are uint8 (H, W) with 0/255. The output frame must equal the input frame bit-exactly
wherever the pipeline did not intend to edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class FrameResult:
    output: np.ndarray                      # BGR uint8, same shape as input
    edited: bool                            # False => output is the untouched input (bypass)
    confidence: float                       # 0..1 confidence that the board geometry is right
    board_mask: np.ndarray | None = None    # detected board face (authorized edit region)
    foreground_mask: np.ndarray | None = None  # pixels inside the board region kept as foreground
    shot_cut: bool = False                  # a camera cut was detected at this frame
    timings_ms: dict[str, float] = field(default_factory=dict)  # per-stage processing times
    debug: dict[str, object] = field(default_factory=dict)      # geometry, tracking state, etc.


class Pipeline(Protocol):
    name: str

    def reset(self) -> None:
        """Forget all temporal state (new video)."""

    def process(self, frame: np.ndarray) -> FrameResult:
        """Process the next frame of a continuous sequence."""


class Passthrough:
    """Reference no-op pipeline: always bypasses. Useful as a control in evaluations."""

    name = "passthrough"

    def reset(self) -> None:
        pass

    def process(self, frame: np.ndarray) -> FrameResult:
        return FrameResult(output=frame, edited=False, confidence=0.0)
