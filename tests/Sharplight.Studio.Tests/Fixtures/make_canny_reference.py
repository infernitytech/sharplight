# Writes a test image and OpenCV's Canny of it (RGB input, as the ControlNet annotators call it).
import sys, numpy as np, cv2
rng = np.random.default_rng(722)
h, w = 72, 96
yy, xx = np.mgrid[0:h, 0:w]
img = np.zeros((h, w, 3), np.float32)
img[..., 0] = 40 + 1.5 * xx
img[..., 1] = 60 + 2.0 * yy
img[..., 2] = 128 + 60 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
cv2.circle(img, (30, 30), 18, (240, 30, 30), -1)
cv2.rectangle(img, (55, 10), (85, 50), (20, 200, 90), -1)
cv2.line(img, (5, 65), (90, 40), (250, 250, 250), 2)
img += rng.normal(0, 12, img.shape)
img = np.clip(img, 0, 255).astype(np.uint8)
edges = cv2.Canny(img, 100, 200)
out = sys.argv[1]
cv2.imwrite(out + "/canny-input.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
cv2.imwrite(out + "/canny-opencv.png", edges)
print(edges.mean() / 255)
