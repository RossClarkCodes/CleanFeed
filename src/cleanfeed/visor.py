"""Prevent board-coloured pinholes on faces crossing dark lettering."""
import cv2
import numpy as np


def seal_visor(strip, mask, score):
    """Restore tiny, high-confidence gaps deep inside a moving face."""
    if score is None or not mask.any():
        return mask
    gaps = ~mask & (score >= 4.)
    if not gaps.any():
        return mask
    density = cv2.blur(mask.astype(np.uint8) * 255, (7, 5))
    holes = gaps & (density >= 210)
    holes[:2] = holes[-2:] = False
    if not holes.any():
        return mask
    # Require a broad patch of matching colour. Single strokes and edges
    # beside a face must stay eligible for print removal.
    b, g, r = cv2.split(strip.astype(np.int16))
    warm = (r > 47) & (r < 164) & (r - b > 6) & (r - g > 8) & (r - g < 49) & (b - g < 17)
    surrounded = cv2.blur(warm.astype(np.uint8) * 255, (11, 5)) >= 174
    return mask | (holes & warm & surrounded)

