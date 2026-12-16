"""
detect_demo.py - run the panic detector on a video and raise a HIGH RISK alert

Usage (VS Code terminal, venv active):
  python detect_demo.py Crowd-Activity-All.avi --umn
  python detect_demo.py C:\\path\\to\\your_video.mp4

Makes, next to the video file:
  <name>_risk.png    risk score over time, with alert periods in red
  <name>_alerts.mp4  the video with a live risk bar and a HIGH RISK banner
Options:
  --umn          the video is the UMN file (hides its red caption, and also shows the real
                 panic periods so you can check each alert against the truth)
  --no-video     skip making the annotated video
  --threshold X  use your own alert threshold instead of the saved one

Important: the detector was trained on the 3 UMN cameras only. It is most reliable on
a camera like those. On a brand-new camera expect many mistakes.
"""
import sys
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import panic_core as pc

HERE = Path(__file__).resolve().parent
UMN_CUTS = (1453, 5596)     # frames where the UMN video jumps to a different camera
TOL_SECONDS = 2.0           # an alert within ~2 s of a real panic counts as correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--umn", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--threshold", type=float)
    args = ap.parse_args()

    det = joblib.load(HERE / "panic_detector.joblib")
    model, M = det["model"], det["min_run"]
    thr = args.threshold if args.threshold is not None else det["threshold"]

    vpath = Path(args.video)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        sys.exit(f"Cannot open {vpath}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / pc.TARGET_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{vpath.name}: {w}x{h}, {fps:.1f} fps. Alert threshold {thr:.2f} "
          f"({M} clips in a row). Analysing ...", flush=True)

    flows = deque(maxlen=pc.T)
    prev, new_flows, i = None, 0, 0
    cuts = list(UMN_CUTS) if args.umn else []
    clip_end, scores = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            if cuts and i >= cuts[0]:       # camera switched: start measuring afresh
                cuts.pop(0)
                prev, new_flows = None, 0
                flows.clear()
            g = pc.prep(f, args.umn)
            if prev is not None:
                flows.append(pc.flow(prev, g))
                new_flows += 1
                if len(flows) == pc.T and new_flows % pc.STRIDE == 0:
                    feats = pc.clip_features(list(flows))
                    scores.append(float(model.predict_proba(feats[None])[0, 1]))
                    clip_end.append(i)
            prev = g
        i += 1
    cap.release()
    n_frames = i
    if not scores:
        sys.exit("Video is too short to analyse.")
    scores = np.array(scores)
    clip_end = np.array(clip_end)

    on = np.array([j >= M - 1 and (scores[j - M + 1:j + 1] >= thr).all() for j in range(len(scores))])
    spans, start = [], None
    for j in range(len(on) + 1):
        if j < len(on) and on[j] and start is None:
            start = j
        if (j == len(on) or not on[j]) and start is not None:
            spans.append((clip_end[start] / fps, clip_end[j - 1] / fps))
            start = None

    truth = []
    lab_path = HERE / "umn_frame_labels.npy"
    if args.umn and lab_path.exists():
        lab = np.load(lab_path).astype(bool)
        st = None
        for k in range(len(lab) + 1):
            if k < len(lab) and lab[k] and st is None:
                st = k
            if (k == len(lab) or not lab[k]) and st is not None:
                truth.append((st / fps, (k - 1) / fps))
                st = None

    def is_real(a, b):
        return any(a <= e + TOL_SECONDS and b >= s0 - TOL_SECONDS for s0, e in truth)

    print(f"\nHIGH RISK alerts: {len(spans)}")
    for a, b in spans:
        tag = ""
        if truth:
            tag = "   <- real panic" if is_real(a, b) else "   <- FALSE ALARM"
        print(f"   from {a:6.1f} s to {b:6.1f} s{tag}")
    if not spans:
        print("   none")
    if truth:
        caught = sum(any(a <= e + TOL_SECONDS and b >= s0 - TOL_SECONDS for a, b in spans)
                     for s0, e in truth)
        false_n = sum(not is_real(a, b) for a, b in spans)
        print(f"\nReal panic events caught: {caught} of {len(truth)}")
        print(f"False alarms: {false_n}")
        print("(This video was used to train the detector, so this is a demo, not a test.)")

    t = clip_end / fps
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(t, scores, lw=1)
    ax.axhline(thr, color="gray", ls="--", lw=1, label=f"alert threshold {thr:.2f}")
    for a, b in spans:
        ax.axvspan(a, b, color="red", alpha=0.25)
    for k, (s0, e) in enumerate(truth):
        ax.axvspan(s0, max(e, s0 + 0.2), ymin=0, ymax=0.05, color="green",
                   label="real panic (UMN labels)" if k == 0 else None)
    ax.set_ylim(0, 1)
    ax.set_xlabel("seconds")
    ax.set_ylabel("risk score")
    ax.set_title(f"{vpath.name}: risk over time (red = HIGH RISK alert)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    png = vpath.with_name(vpath.stem + "_risk.png")
    fig.savefig(png, dpi=130)
    print(f"Saved: {png.name}")

    if args.no_video:
        return
    out_path = vpath.with_name(vpath.stem + "_alerts.mp4")
    cap = cv2.VideoCapture(str(vpath))
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        j = int(np.searchsorted(clip_end, f_idx, side="right")) - 1
        if j >= 0:
            s = scores[j]
            alarm = bool(on[j])
            col = (0, 0, 255) if alarm else (0, int(255 * (1 - s)), int(255 * s))
            cv2.rectangle(frame, (0, h - 14), (int(w * s), h), col, -1)
            cv2.putText(frame, f"risk {s:.2f}", (6, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if alarm:
                cv2.rectangle(frame, (0, 0), (w, 30), (0, 0, 255), -1)
                cv2.putText(frame, "HIGH RISK ALERT", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(frame)
        f_idx += 1
    cap.release()
    vw.release()
    print(f"Saved: {out_path.name}")


if __name__ == "__main__":
    main()