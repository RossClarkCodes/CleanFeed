"""Distinguish contiguous amber print from the narrower yellow rail beneath it."""
from dataclasses import replace

import cv2
import numpy as np

from cleanfeed.geometry import YELLOW_HI, YELLOW_LO, detect_board


def _amber(small):
    """Find a solid orange band with a distinct gold base over neutral ice."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    amber = cv2.inRange(hsv, YELLOW_LO, (18, 255, 255))
    h, w = amber.shape
    kernel = np.ones((max(7, round(.024 * h)), 1), np.uint8)
    stack = cv2.erode(amber, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(stack) < .12 * w:
        return None
    columns = np.flatnonzero(stack.max(0))
    if len(columns) < .03 * w:
        return None
    rows = np.arange(h)[:, None]
    gold = cv2.inRange(hsv[:, columns], (20, *YELLOW_LO[1:]), YELLOW_HI) > 0
    base = h - 1 - np.argmax(gold[::-1], axis=0)
    ice = small[np.minimum(base + 3, h - 1), columns]
    near = (gold & (rows > base - 5)).sum(0)
    upper = ((amber[:, columns] > 0) & (rows > base - 21) & (rows <= base - 3)).sum(0)
    valid = (near >= 3) & (upper >= 5) & (ice.min(1) > 142) & (np.ptp(ice, axis=1) < 62)
    if np.count_nonzero(valid) < .024 * w:
        return None
    confirmed = np.zeros((1, w), np.uint8)
    confirmed[0, columns] = valid
    local = cv2.dilate(confirmed, np.ones((1, 33), np.uint8))[0] > 0
    amber[:, ~local] = 0
    return amber


def separate_amber(first, small, width):
    """Retry only a well-supported merged panel, leaving remote fits untouched."""
    if first is None or first.confidence < .72:
        return first
    amber = _amber(small)
    if amber is None:
        return first
    h, w = small.shape[:2]
    frame = np.empty((round(h * width / w), width, 0), np.uint8)
    second = detect_board(frame, w, small=small, search=cv2.bitwise_not(amber))
    if second is None or second.confidence < .78 or (first.x0, first.x1) != (second.x0, second.x1):
        return first
    # Reject small shifts to avoid reacting to normal chroma bleed.
    if np.max(second.kick_top - first.kick_top) < .005 * width:
        return first
    # Even a small local change can shift the global height model at the
    # opposite end. Feather only the affected columns into the original fit.
    area = cv2.dilate(amber.max(0, keepdims=True), np.ones((1, 55), np.uint8))
    blend = cv2.blur(area.astype(np.float32) / 255., (35, 1))
    weight = cv2.resize(blend, (width, 1))[0, first.x0:first.x1]

    def mix(a, b):
        return (1 - weight) * a + weight * b

    return replace(first, kick_top=mix(first.kick_top, second.kick_top),
                   kick_bottom=mix(first.kick_bottom, second.kick_bottom),
                   board_top=mix(first.board_top, second.board_top),
                   evidence=np.where(weight > .5, second.evidence, first.evidence))
