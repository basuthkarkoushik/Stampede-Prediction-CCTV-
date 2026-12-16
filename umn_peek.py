"""
umn_peek.py - look inside Crowd-Activity-All.avi (no training)

Prints the video details and saves two pictures:
  umn_contact_sheet.jpg  - 24 frames spread across the video
  umn_motion.png         - how much motion there is over time (+ detected scene cuts)

Run:  python umn_peek.py
"""
from pathlib import Path
import cv2
import numpy as np

VIDEO = Path(__file__).resolve().parent / "Crowd-Activity-All.avi"
OUT = Path(__file__).resolve().parent

cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise SystemExit(f"Cannot open {VIDEO}")
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Size: {w}x{h}   fps: {fps:.1f}   frames reported: {n_reported}")

frames_small, diffs, motion = [], [], []
thumbs = {}
prev = None
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (64, 64)), cv2.COLOR_BGR2GRAY), (3, 3), 0)
    if prev is None:
        diffs.append(0.0)
        motion.append(0.0)
    else:
        diffs.append(float(np.abs(g.astype("float32") - prev.astype("float32")).mean()))
        fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        motion.append(float(np.hypot(fl[..., 0], fl[..., 1]).mean()))
    prev = g
    frames_small.append(None)
    if i % 50 == 0:
        thumbs[i] = cv2.resize(f, (160, 120))
    i += 1
cap.release()

n = i
diffs = np.asarray(diffs)
motion = np.asarray(motion)
print(f"Frames read: {n}   duration: {n / max(fps, 1):.1f} s")

# scene cuts = sudden big jump in frame difference
thr = max(25.0, 6 * float(np.median(diffs[1:])) + 10)
cuts = [k for k in range(1, n) if diffs[k] > thr and diffs[k] >= diffs[max(0, k - 2):k + 3].max()]
print(f"Detected scene cuts (frame numbers): {cuts}")
print(f"-> {len(cuts) + 1} segments")

# contact sheet: 24 evenly spaced frames
cap = cv2.VideoCapture(str(VIDEO))
picks = np.linspace(0, n - 1, 24).astype(int)
tiles = []
for p in picks:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(p))
    ok, f = cap.read()
    if not ok:
        f = np.zeros((h, w, 3), np.uint8)
    t = cv2.resize(f, (213, 160))
    cv2.putText(t, str(int(p)), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(t)
cap.release()
rows = [np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(4)]
cv2.imwrite(str(OUT / "umn_contact_sheet.jpg"), np.vstack(rows))

# motion curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 3.5))
sm = np.convolve(motion, np.ones(15) / 15, mode="same")
ax.plot(sm, lw=1)
for c in cuts:
    ax.axvline(c, color="red", alpha=0.5, lw=1)
ax.set_xlabel("frame")
ax.set_ylabel("avg motion")
ax.set_title("Motion over time (red lines = detected scene cuts)")
fig.tight_layout()
fig.savefig(OUT / "umn_motion.png", dpi=130)
print("Saved: umn_contact_sheet.jpg and umn_motion.png")
