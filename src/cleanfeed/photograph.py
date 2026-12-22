"""Recover printed photos which the semantic board mask mistakes for a skater."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np


def bridge_photo(g, width):
    """Leave the detection unchanged unless both edges jump inside the frame."""
    if g is None or g.width < max(2, .65 * width):
        return g
    step = np.abs(np.diff(g.kick_top))
    if step.max() < .009 * width:
        return g
    height = g.kick_top - g.board_top
    h = np.median(height[::9])
    if h < .035 * width or np.ptp(g.kick_top) < .075 * width:
        return g
    jumps = np.flatnonzero(step > .145 * h)
    if len(jumps) < 2:
        return g
    lo = jumps[0] - round(.20 * h)
    hi = jumps[-1] + round(.20 * h)
    if lo < 1 or hi >= g.width-1 or not .60 * h < hi - lo < 3.8 * h:
        return g
    if abs(height[lo] - height[hi]) > .23 * h or abs(g.kick_top[hi] - g.kick_top[lo]) > .5 * (hi - lo):
        return g
    if np.max(abs(np.diff(g.board_top[lo:hi]))) < .15 * h:
        return g

    def line(a):
        out = a.copy()
        out[lo:hi+1] = np.linspace(out[lo], out[hi], hi-lo+1)
        return out
    evidence = g.evidence.copy()
    evidence[lo+1:hi] = False
    return replace(g, kick_top=line(g.kick_top), board_top=line(g.board_top),
                   kick_bottom=line(g.kick_bottom), evidence=evidence)


def _photo(strip):
    """Detect wide runs of continuous-tone warm print next to orange type."""
    if strip.shape[1] < 480 or len(strip) != 32:
        return None
    b, g, r = cv2.split(strip[3:-3:3, ::5].astype(np.int16))
    vivid = (r > 122) & (r - g > 62) & (g - b > 16) & (r - b > 96)
    if vivid.mean() < .15 or sum(np.mean(z) > .08 for z in np.array_split(vivid, 4, axis=1)) < 3:
        return None
    b, g, r = cv2.split(strip.astype(np.int16))
    # A printed photo mixes brown and gold at several intensities. Solid
    # warm panels and the lower rail alone must never trigger a repair.
    paper = (r - b >= 38) & (r - b < 91) & (r - g > 12) & (g - b > -4)
    deep = paper & (r < 158) & (g < 100)
    gold = paper & (r > 150) & (g > 115)
    n = cv2.blur(paper.view(np.uint8) * 255, (31, 21))
    a = cv2.blur(deep.view(np.uint8) * 255, (31, 21))
    c = cv2.blur(gold.view(np.uint8) * 255, (31, 21))
    mixed = (n > 136) & (a > 17) & (c > 17)
    if mixed.sum() < 340:
        return None
    return mixed, b, g, r


def protect_photo(strip, mask, occ, context, protected, moving=None):
    if context is None or not mask.any():
        return mask
    data = _photo(strip)
    if data is None:
        return mask
    mixed, b, g, r = data
    # Avoid changing warm uniforms extending below the kickplate.
    cb, cg, cr = cv2.split(context[59:80].astype(np.int16))
    below = (cr - cg > 38) & (cr - cb > 50) & (cr > 95)
    players = cv2.dilate((below.sum(axis=0) >= 4).view(np.uint8)[None], np.ones((1, 33), np.uint8))
    area = cv2.dilate(mixed.view(np.uint8), np.ones((33, 67), np.uint8)) > 0
    # Isolate the flat, vivid type that repeats around the photo.
    lettering = (r - g > 65) & (g - b > 22) & (r - b > 99) & (r > 133) & (g < 143)
    # A pattern partially under a white helmet can match a face.
    # Preserve the current pixels just below the brightest neutral patches.
    pale = (b > 178) & (g > 184) & (r > 185) & (abs(b - r) < 28)
    dome = cv2.blur(pale.view(np.uint8) * 255, (7, 3)) > 140
    under = cv2.dilate(dome.view(np.uint8), np.ones((8, 13), np.uint8), anchor=(6, 7))
    warm = (r > 71) & (r - b > 24) & (r - g > 8) & (g - b > -14)
    # Protect dark or narrow structures and the edges of pale equipment.
    body = (r < 63) | (b > r + 10) | (g > r + 13) | ((r - b < 14) & (r > 107))
    guard = cv2.dilate(body.view(np.uint8), np.ones((3, 5), np.uint8))
    # The pale gaps between printed letters also trigger the equipment guard.
    # Relax only the pale-edge margin around dense, vividly coloured ink.
    # Keep dark sticks, cool uniforms and every explicit protection intact.
    dense = cv2.blur(lettering.view(np.uint8) * 255, (11, 7)) > 61
    rim = (r - g > 41) & (g - b > 14) & (r - b > 69) & (r > 134) & (g < 159)
    hard = (r < 90) | (b > r + 8) | (g > r + 9) | ((r - b < 14) & (r < 141))
    edge = cv2.dilate(hard.view(np.uint8), np.ones((5, 7), np.uint8))
    flat = dense & rim & (edge == 0)
    remove = ((area & warm & (under == 0)) | lettering) & (guard == 0)
    remove = (remove | flat) & (players == 0) & ~protected
    # Solid lettering also passes close to the red goal frame. Its red posts
    # can trigger the broad uniform check. Distinguish orange sleeves by
    # their stronger green channel, and require a dense orange stroke
    # near matching print that was already visible on this board.
    orange_below = (cr - cg > 30) & (cr - cb > 48) & (cr > 90) & (cg - cb >= 7)
    sleeve = cv2.dilate((orange_below.sum(0) >= 3).view(np.uint8)[None], np.ones((1, 59), np.uint8))
    exposed = cv2.blur((lettering & (~mask | remove)).view(np.uint8) * 255, (75, 33)) > 7
    type_area = cv2.blur(lettering.view(np.uint8) * 255, (13, 7)) > 41
    strong = (r - g > 44) & (g - b >= 14) & (r - b > 68) & (r > 125) & (g < 159)
    pale_edge = (r - g > 27) & (g - b >= 8) & (r - b > 43) & (r > 145) & (g < 173)

    dark = (r < 91) | (b > r + 5) | (g > r + 7) | ((r - b < 14) & (r < 125))
    proximity = cv2.dilate(dark.view(np.uint8), np.ones((3, 3), np.uint8))
    print_edge = (strong | pale_edge) & (proximity == 0)
    print_edge &= type_area & exposed & (sleeve == 0) & ~protected
    print_edge &= cv2.cvtColor(strip.astype(np.uint8), cv2.COLOR_BGR2GRAY) > 75
    if moving is not None:
        print_edge &= moving == 0
    print_edge[:1] = print_edge[-2:] = False
    remove |= print_edge
    remove[-2:, occ] = False
    return mask & ~remove
