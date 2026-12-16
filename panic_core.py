"""
panic_core.py - shared code for build_detector.py and detect_demo.py
(do not run this file directly)
"""
import numpy as np
import cv2



def motion_features(X):
    """A few simple numbers per clip: how much, how fast, how chaotic the motion is.
    (Same code as in train_cv.py, copied here so the detector does not need TensorFlow.)"""
    feats = []
    for c in X:
        c = c.astype("float32")
        dx, dy, mag = c[..., 0], c[..., 1], c[..., 2]
        per_frame = mag.mean(axis=(1, 2))
        ang = np.arctan2(dy, dx)
        hist, _ = np.histogram(ang, bins=8, range=(-np.pi, np.pi), weights=mag)
        p = hist / (hist.sum() + 1e-8)
        entropy = -(p * np.log(p + 1e-8)).sum()          # high = people move in all directions
        feats.append([mag.mean(), mag.std(), per_frame.std(), np.percentile(mag, 95),
                      (mag > 0.3).mean(), (mag > 0.6).mean(),
                      np.abs(dx).mean(), np.abs(dy).mean(),
                      abs(dx.mean()), abs(dy.mean()), entropy])
    return np.asarray(feats, dtype="float32")

R = 128               # frames are shrunk to R x R
T = 10                # one clip = T optical-flow frames
STRIDE = 3            # a new clip every 3 flow frames
TARGET_FPS = 10       # motion is measured at about 10 frames per second
FLOW_SCALE = 3.0
CAPTION = (0, 50, 0, 220)   # UMN red caption area (rows y0..y1, columns x0..x1)


def prep(frame, mask_caption=False):
    """BGR frame -> blurred gray R x R. mask_caption hides the UMN caption."""
    f = frame
    if mask_caption:
        f = frame.copy()
        y0, y1, x0, x1 = CAPTION
        f[y0:y1, x0:x1] = 128
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.resize(g, (R, R)), (3, 3), 0)


def flow(a, b):
    """Optical flow between two prepared frames -> (R, R, 3): flow_x, flow_y, magnitude."""
    fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0) * (64.0 / R)
    mag = np.hypot(fl[..., 0], fl[..., 1])
    return np.dstack([np.clip(fl[..., 0] / FLOW_SCALE, -1, 1),
                      np.clip(fl[..., 1] / FLOW_SCALE, -1, 1),
                      np.clip(mag / FLOW_SCALE, 0, 1)]).astype(np.float32)


def clip_features(flows):
    """List of T flow arrays -> 11 simple motion numbers."""
    return motion_features(np.asarray([flows], dtype="float32"))[0]