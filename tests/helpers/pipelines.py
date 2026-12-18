"""Ground-truth-driven test pipelines: an oracle that must pass every acceptance threshold and
deliberately broken variants that must each fail a specific one. They prove the judge can both
pass and fail; they are test fixtures only and must never be shipped as engines.

Each pipeline is built from the exact list of ``SynthFrame`` objects it will be fed and checks
that the frame it receives is the expected input.
"""

from __future__ import annotations

import cv2
import numpy as np

from cleanfeed.api import FrameResult
from cleanfeed_eval.synth import SynthFrame


class _GTPipeline:
    name = "gt-base"

    def __init__(self, frames: list[SynthFrame]):
        self.frames = frames
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    def process(self, frame: np.ndarray) -> FrameResult:
        gt = self.frames[self.i]
        self.i += 1
        if not np.array_equal(frame, gt.frame_ads):
            raise AssertionError(f"{self.name}: unexpected input at frame {gt.index}")
        out = self.make_output(gt, frame)
        edited = not np.array_equal(out, frame)
        return FrameResult(output=out, edited=edited, confidence=1.0 if edited else 0.0,
                           board_mask=gt.board_mask if edited else None)

    def make_output(self, gt: SynthFrame, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class OraclePipeline(_GTPipeline):
    """Returns the ground-truth clean frame (clean board composited with the original foreground)."""

    name = "oracle"

    def make_output(self, gt, frame):
        return gt.frame_clean.copy()


class ConservativeOraclePipeline(OraclePipeline):
    """Ground-truth clean board, but every pixel with any foreground (alpha > 0.02) is passed
    through unchanged: what a perfect but conservative engine produces."""

    name = "conservative-oracle"

    def make_output(self, gt, frame):
        out = super().make_output(gt, frame)
        keep = gt.fg_mask > 0
        out[keep] = frame[keep]
        return out


class BlankForegroundPipeline(OraclePipeline):
    """Paints board-white over every foreground pixel on the board face (erases players/sticks)."""

    name = "blank-foreground"

    def make_output(self, gt, frame):
        out = super().make_output(gt, frame)
        m = (gt.board_mask > 0) & (gt.fg_mask > 0)
        out[m] = (224, 230, 234)
        return out


class ThinEraserPipeline(OraclePipeline):
    """Erases only thin objects (sticks, puck, stanchions) where they cross the board face."""

    name = "thin-eraser"

    def make_output(self, gt, frame):
        out = super().make_output(gt, frame)
        thin_ids = [k for k, o in gt.objects.items() if o.thin]
        if thin_ids:
            m = np.isin(gt.fg_instances, thin_ids) & (gt.board_mask > 0)
            k = np.ones((3, 3), np.uint8)
            m = cv2.dilate(m.astype(np.uint8), k) > 0
            # recover the clean board under the eraser from the nearest clean pixels
            out[m] = (224, 230, 234)
        return out


class TouchOutsidePipeline(OraclePipeline):
    """Oracle, but also alters a 24x24 block of the crowd/ice on every frame (outside the board)."""

    name = "touch-outside"

    def make_output(self, gt, frame):
        out = super().make_output(gt, frame)
        blk = out[2:26, 2:26]
        keep = gt.board_mask[2:26, 2:26] > 0
        blk[~keep] = 255 - blk[~keep]
        return out


class SlowLockPipeline(_GTPipeline):
    """Passthrough for the first ``delay`` frames of every shot, then oracle (too slow to lock on)."""

    name = "slow-lock"
    delay = 10

    def make_output(self, gt, frame):
        if gt.frame_in_shot < self.delay:
            return frame.copy()
        return gt.frame_clean.copy()


class FlickerPipeline(OraclePipeline):
    """Oracle with a +/-5 level brightness wobble on the visible board on alternate frames."""

    name = "flicker"

    def make_output(self, gt, frame):
        out = super().make_output(gt, frame)
        if gt.shot_type == "wide" and gt.index % 2:
            m = (gt.board_mask > 0) & (gt.fg_mask == 0)
            out[m] = np.clip(out[m].astype(np.int16) + 5, 0, 255).astype(np.uint8)
        return out


class DimBoardPipeline(OraclePipeline):
    """Oracle with the visible board darkened by 15 levels: ads removed but the board looks wrong."""

    name = "dim-board"

    def make_output(self, gt, frame):
        out = super().make_output(gt, frame)
        if gt.shot_type == "wide":
            m = (gt.board_mask > 0) & (gt.fg_mask == 0)
            out[m] = np.clip(out[m].astype(np.int16) - 15, 0, 255).astype(np.uint8)
        return out


class StaleGeometryPipeline(OraclePipeline):
    """After every cut, keeps painting the previous shot's board region white for 3 frames."""

    name = "stale-geometry"

    def __init__(self, frames):
        super().__init__(frames)
        self.last_board = None
        self.prev_shot_board = None

    def reset(self) -> None:
        super().reset()
        self.last_board = self.prev_shot_board = None

    def make_output(self, gt, frame):
        if gt.is_cut:
            self.prev_shot_board = self.last_board
        out = super().make_output(gt, frame)
        if self.prev_shot_board is not None and gt.frame_in_shot < 3:
            out[self.prev_shot_board > 0] = (224, 230, 234)
        self.last_board = gt.board_mask
        return out


class CloseupTamperPipeline(OraclePipeline):
    """Oracle, but changes a single pixel by one level in every close-up frame."""

    name = "closeup-tamper"

    def make_output(self, gt, frame):
        out = super().make_output(gt, frame)
        if gt.shot_type != "wide":
            out[0, 0, 0] = np.uint8((int(out[0, 0, 0]) + 1) % 256)
        return out


BROKEN = {
    # pipeline class -> threshold keys it must fail
    BlankForegroundPipeline: {"foreground.max_altered_fraction", "foreground.max_altered_fraction_per_object"},
    ThinEraserPipeline: {"foreground.thin_object_min_retained", "foreground.max_altered_fraction_per_object"},
    TouchOutsidePipeline: {"outside.max_altered_fraction"},
    SlowLockPipeline: {"temporal.max_lock_on_frames"},
    FlickerPipeline: {"temporal.max_mean_flicker"},
    DimBoardPipeline: {"board_fidelity.min_psnr_db"},
    StaleGeometryPipeline: {"fallback.max_stale_geometry_frames"},
    CloseupTamperPipeline: {"fallback.non_rink_max_changed_px"},
}
