"""Quick look at the reference stills: enlarged board crop and HSV stats."""
import cv2
import numpy as np

a = cv2.imread("data/reference/broadcast_ads.jpg")
b = cv2.imread("data/reference/target_clean.jpg")
print("ads", a.shape, "clean", b.shape)
crop = a[40:200, 0:596]
cv2.imwrite("out/ref_crop_x3.png", cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
bs = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
cv2.imwrite("out/ref_pair.png", np.vstack([a, bs]))
