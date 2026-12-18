"""Side-by-side canvases for the display (labels are drawn by Qt on top, not burned in).

Same layout as ``cleanfeed.cli.side_by_side``: two half-size pictures, vertically centred.
"""

from __future__ import annotations

import cv2
import numpy as np


def sbs_layout(w: int, h: int) -> tuple[int, int, int, int]:
    """(half_w, half_h, y, right_x) of the side-by-side canvas for a W x H frame."""
    hw, hh = (w // 2) & ~1, (h // 2) & ~1
    return hw, hh, (h - hh) // 2, w - hw


def compose_sbs_np(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    h, w = left.shape[:2]
    hw, hh, y, rx = sbs_layout(w, h)
    canvas = np.zeros_like(left)
    canvas[y:y + hh, :hw] = cv2.resize(left, (hw, hh), interpolation=cv2.INTER_AREA)
    canvas[y:y + hh, rx:rx + hw] = cv2.resize(right, (hw, hh), interpolation=cv2.INTER_AREA)
    return canvas


def edit_overlay_rgba(board_mask: np.ndarray, foreground_mask: np.ndarray | None, factor: int = 4,
                      alpha: int = 80) -> np.ndarray:
    """Quarter-res premultiplied white RGBA tint of the edited pixels (board minus kept foreground)."""
    edit = board_mask if foreground_mask is None else cv2.subtract(board_mask, foreground_mask)
    h, w = edit.shape
    small = cv2.resize(edit, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    v = cv2.convertScaleAbs(small, alpha=alpha / 255.0)
    return cv2.merge([v, v, v, v])


def compose_sbs_torch(left, right):
    import torch
    import torch.nn.functional as F  # noqa: N812

    h, w = left.shape[:2]
    hw, hh, y, rx = sbs_layout(w, h)
    pair = torch.stack([left, right]).permute(0, 3, 1, 2).float()
    halves = F.interpolate(pair, size=(hh, hw), mode="area").add_(0.5).clamp_(0, 255).to(torch.uint8)
    halves = halves.permute(0, 2, 3, 1)
    canvas = torch.zeros_like(left)
    canvas[y:y + hh, :hw] = halves[0]
    canvas[y:y + hh, rx:rx + hw] = halves[1]
    return canvas
