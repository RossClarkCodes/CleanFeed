"""Probe: how separable are kickplate / board / cap colours in the reference frame?"""
import cv2
import numpy as np

a = cv2.imread("data/reference/broadcast_ads.jpg")
hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)
yellow = ((h >= 15) & (h <= 38) & (s >= 80) & (v >= 110)).astype(np.uint8) * 255
white = ((s <= 40) & (v >= 170)).astype(np.uint8) * 255
red = (((h <= 8) | (h >= 170)) & (s >= 90) & (v >= 60)).astype(np.uint8) * 255
vis = np.zeros_like(a)
vis[white > 0] = (200, 200, 200)
vis[yellow > 0] = (0, 220, 255)
vis[red > 0] = (0, 0, 200)
cv2.imwrite("out/probe_colors_x2.png", cv2.resize(np.hstack([a, vis]), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
# column profile at a few x positions through the far boards
for x in (300, 420, 520):
    col = hsv[40:120, x]
    print("x", x, [(40 + i, *map(int, c)) for i, c in enumerate(col) if i % 2 == 0][:40])
