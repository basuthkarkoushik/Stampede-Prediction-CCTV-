"""
umn_labels.py - read the "Abnormal Crowd Activity" caption in the UMN video

The UMN video prints a red "Abnormal Crowd Activity" caption (top-left) on every
frame where the panic is happening. That caption is the dataset's own answer key.
This script finds those frames, so we get exact Normal / Abnormal labels.

Saves:
  umn_frame_labels.npy  - True/False per frame (True = abnormal)
  umn_labels.png        - picture to check the detection
  umn_overlay_crop.png  - zoom on the caption area (frames 1344 and 3366)

Run:  python umn_labels.py
"""
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import median_filter

VIDEO = Path(__file__).resolve().parent / "Crowd-Activity-All.avi"
OUT = Path(__file__).resolve().parent

# top-left strip where the caption appears: rows y0..y1, columns x0..x1
Y0, Y1, X0, X1 = 0, 50, 0, 220
MIN_RED_PIXELS = 40      # a frame counts as "caption visible" above this ...
MIN_RED_COLUMNS = 50     # ... and only if the red spreads over this many columns (text is wide, a shirt is not)
MIN_RUN = 10             # ignore detections shorter than 10 frames (the last panic is very short)

cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise SystemExit(f"Cannot open {VIDEO}")

counts, cols, crops = [], [], {}
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    reg = f[Y0:Y1, X0:X1].astype(int)
    b, g, r = reg[..., 0], reg[..., 1], reg[..., 2]
    red = (r > 110) & (r > g + 60) & (r > b + 60)
    counts.append(int(red.sum()))
    cols.append(int(red.any(axis=0).sum()))
    if i in (1344, 3366):
        crops[i] = cv2.resize(f[Y0:Y1, X0:X1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    i += 1
cap.release()
counts = np.asarray(counts)
cols = np.asarray(cols)
n = len(counts)

raw = (counts >= MIN_RED_PIXELS) & (cols >= MIN_RED_COLUMNS)
flag = median_filter(raw.astype(np.uint8), size=5).astype(bool)

# runs of consecutive abnormal frames
runs, start = [], None
for k in range(n + 1):
    on = k < n and flag[k]
    if on and start is None:
        start = k
    if not on and start is not None:
        if k - start >= MIN_RUN:
            runs.append((start, k - 1))
        start = None
keep = np.zeros(n, bool)
for a, b_ in runs:
    keep[a:b_ + 1] = True
np.save(OUT / "umn_frame_labels.npy", keep)

print(f"Frames: {n}")
print(f"Red pixels in caption area: median {np.median(counts):.0f}, "
      f"at frame 1344 = {counts[1344] if n > 1344 else '-'} (spread {cols[1344] if n > 1344 else '-'} columns), "
      f"at frame 3366 = {counts[3366] if n > 3366 else '-'} (spread {cols[3366] if n > 3366 else '-'} columns)")
print(f"Abnormal frames: {int(keep.sum())} of {n}  ({keep.mean() * 100:.1f}%)")
print(f"Abnormal segments found: {len(runs)}   (the UMN dataset should have 11)")
for a, b_ in runs:
    print(f"   frames {a:5d} - {b_:5d}   ({b_ - a + 1} frames, {(b_ - a + 1) / 30:.1f} s)")

# pictures
if crops:
    cv2.imwrite(str(OUT / "umn_overlay_crop.png"), np.vstack(list(crops.values())))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(counts, lw=0.8)
ax.axhline(MIN_RED_PIXELS, color="gray", ls="--", lw=1)
for a, b_ in runs:
    ax.axvspan(a, b_, color="red", alpha=0.25)
ax.set_xlabel("frame")
ax.set_ylabel("red pixels in caption area")
ax.set_title("Caption detection (red bands = frames labelled Abnormal)")
fig.tight_layout()
fig.savefig(OUT / "umn_labels.png", dpi=130)
print("Saved: umn_frame_labels.npy, umn_labels.png, umn_overlay_crop.png")