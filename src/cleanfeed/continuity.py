"""Bound the rate at which cleanup appears or disappears inside an exported shot."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


def rink_level(rail: float, board_height: float) -> bool:
    """Low, tight camera where skaters and goal frames can fill the entire board face.

    Measurements are medians divided by picture height. Requiring both protects
    high-angle pans in which just the end of the curve reaches mid-picture.
    """
    return rail > .48 and board_height > .112


def _low_angle(frame, result):
    geometry = getattr(result, "debug", {}).get("geometry")
    if geometry is None:
        return False
    height = frame.shape[0]
    rail = geometry.kick_top
    if not len(rail) or rail.max() <= .48 * height:
        return False
    return rink_level(np.median(rail) / height, np.median(rail - geometry.board_top) / height)


def transitions(stream, fps: float):
    """Yield input, result and cleanup opacity, with at most 200 ms of lookahead at 60 Hz.

    The queue holds a short tail of the current run. A confirmed cut can switch instantly.
    A tracking failure inside a shot instead lets the picture return to the source gradually.
    Only two versions of the same instant are mixed, so sticks and pucks cannot leave trails.
    """
    span = max(2, min(12, round(float(fps) * .2)))
    pending = deque()
    age = 0
    at_cut = True

    def emit(to_gap: bool):
        distance = len(pending)
        raw, result, index = pending.popleft()
        if to_gap and age <= span:
            return raw, result, 0.
        depth = min(span if at_cut else index, distance if to_gap else span, span)
        t = depth / span
        return raw, result, t * t * (3 - 2 * t)

    for frame, result in stream:
        cut = getattr(result, "shot_cut", False)
        usable = result.edited and not _low_angle(frame, result)
        if cut or not usable:
            while pending:
                yield emit(not cut)
            age = 0
            at_cut = cut
        if not usable:
            yield frame, result, 0.
            continue
        age += 1
        pending.append((frame, result, age))
        if len(pending) > span:
            yield emit(False)
    while pending:
        yield emit(False)


def composite(frame, cleaned, opacity: float):
    """Return the source, a full edit, or a same-frame transition on CPU or GPU."""
    if opacity <= 0:
        return frame
    if opacity >= 1:
        return cleaned
    if isinstance(frame, np.ndarray):
        return cv2.addWeighted(frame, 1 - opacity, cleaned, opacity, 0)
    return frame.float().lerp_(cleaned.float(), opacity).round_().byte()
