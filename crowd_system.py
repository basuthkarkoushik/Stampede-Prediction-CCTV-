"""
crowd_system.py - the complete system in one script

For every moment of a video it:
  1. COUNTS people (YOLOv8)                       -> crowd density
  2. MEASURES panic motion (our trained detector) -> panic risk and HIGH RISK alert
  3. Decides the level  LOW / MEDIUM / HIGH       -> and shows what to do (impact minimization)

Usage (VS Code terminal, venv active):
  python crowd_system.py Crowd-Activity-All.avi --umn
  python crowd_system.py C:\\path\\to\\your_video.mp4 --capacity 40

Makes, next to the video file:
  <name>_system.mp4   the video with people boxes, risk bar, level banner and suggested actions
  <name>_system.png   people count and panic risk over time

Options:
  --umn          the video is the UMN file (hides its red caption, resets at its camera cuts)
  --capacity N   how many people this area can safely hold (default 20). Crowd % = people / capacity
  --seconds N    only analyse the first N seconds (quick test)
  --threshold X  use your own panic threshold instead of the saved one
  --no-zones     ignore the zones saved for this video (draw zones in the dashboard or with zone_editor.py)

Honest notes:
  * The panic detector was trained on the 3 UMN cameras only. On a new camera expect mistakes.
  * People counts are approximate (small or hidden people are missed in dense crowds).
  * The actions are fixed rules, not learned.
"""
import os
import sys
import argparse
from collections import deque
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # avoids a Windows torch + numpy library clash

import numpy as np
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

import panic_core as pc
from analytics import make_analyzer, draw_overlay

HERE = Path(__file__).resolve().parent
UMN_CUTS = (1453, 5596)     # frames where the UMN video jumps to another camera
YOLO_FPS = 5                # count people about 5 times per second
CONF = 0.25                 # YOLO confidence needed to count a person
COUNT_SMOOTH = 5            # people count = median of the last 5 counts
PANEL_H = 130
from rules import (decide, HOLD_SECONDS, WATCH_AT, CROWDED, FULL, COLORS,     # noqa: F401  (re-exported)
                   UNKNOWN_ACTIONS)


def put(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render(frame, boxes, count_s, capacity, risk, thr, level, title, actions, scale, mask_caption=False,
           panel=True, overlay=None):
    """Frame + people boxes + banner + info panel with suggested actions -> one image.
    overlay: optional function(disp) that draws zones, lines and camera health on the picture."""
    h, w = frame.shape[:2]
    ow, oh = int(round(w * scale)), int(round(h * scale))
    unknown = level == "UNKNOWN"
    density = (count_s or 0) / max(1, capacity)
    disp = frame.copy()
    if mask_caption:
        y0, y1, x0, x1 = pc.CAPTION
        disp[y0:y1, x0:x1] = 128                          # hide the UMN red caption in the output too
    disp = cv2.resize(disp, (ow, oh), interpolation=cv2.INTER_LINEAR)
    if unknown:
        disp = (disp * 0.45).astype(np.uint8)             # dim the picture: it cannot be trusted
    for x1_, y1_, x2_, y2_ in ([] if unknown else boxes):
        cv2.rectangle(disp, (int(x1_ * scale), int(y1_ * scale)),
                      (int(x2_ * scale), int(y2_ * scale)), (255, 200, 0), 1)
    if overlay is not None:
        overlay(disp)
    col = COLORS[level]
    if level != "LOW":
        cv2.rectangle(disp, (0, 0), (ow, 34), col, -1)
        put(disp, title if unknown else f"{level} RISK - {title}", (10, 24), 0.8, thick=2)
    if not panel:                                        # the web dashboard shows the numbers itself
        return disp
    panel = np.zeros((PANEL_H, ow, 3), np.uint8)
    cv2.rectangle(panel, (0, 0), (8, PANEL_H), col, -1)
    if unknown:
        put(panel, "People and panic risk: unknown (no usable picture)", (20, 24), 0.65)
    else:
        put(panel, f"People: {count_s}      Crowd: {density * 100:.0f}% of capacity ({capacity})", (20, 24), 0.65)
        put(panel, f"Panic risk: {risk:.2f}", (20, 50), 0.65)
        bar_x0, bar_w = 190, max(60, min(300, ow - 220))
        cv2.rectangle(panel, (bar_x0, 38), (bar_x0 + bar_w, 54), (80, 80, 80), 1)
        cv2.rectangle(panel, (bar_x0, 38), (bar_x0 + int(bar_w * min(1.0, risk)), 54), col, -1)
        tx = bar_x0 + int(bar_w * min(1.0, thr))
        cv2.line(panel, (tx, 34), (tx, 58), (255, 255, 255), 1)       # alert threshold mark
    for k, a in enumerate(actions[:3]):
        put(panel, f"> {a}", (20, 80 + 22 * k), 0.6, (255, 255, 255) if level != "LOW" else (180, 180, 180))
    return np.vstack([disp, panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--umn", action="store_true")
    ap.add_argument("--capacity", type=int, default=20)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--no-zones", action="store_true", help="ignore the zones saved for this video")
    args = ap.parse_args()

    det = joblib.load(HERE / "panic_detector.joblib")
    forest, M = det["model"], det["min_run"]
    thr = args.threshold if args.threshold is not None else det["threshold"]

    vpath = Path(args.video)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        sys.exit(f"Cannot open {vpath}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_s = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    if args.seconds:
        total_s = min(total_s, args.seconds)
    ystep = max(1, round(fps / YOLO_FPS))
    scale = max(1, int(np.ceil(800 / w)))
    ow, oh = w * scale, h * scale

    an, scfg, cam_key, warns = make_analyzer(forest, M, thr, args.capacity, str(vpath), live=False,
                                             umn=args.umn, use_zones=not args.no_zones, track=False)
    for msg in warns:
        print("  note:", msg)
    print(f"{vpath.name}: {w}x{h}, {fps:.1f} fps, {total_s:.0f} s. "
          f"Crowd capacity {args.capacity} people, {len(an.zrt)} zone(s). Loading YOLO ...", flush=True)
    yolo = YOLO(args.model)

    out_path = vpath.with_name(vpath.stem + "_system.mp4")
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh + PANEL_H))

    counts = deque(maxlen=COUNT_SMOOTH)
    i, det_seq = 0, 0
    cuts = list(UMN_CUTS) if args.umn else []
    boxes = np.zeros((0, 4))
    count_s, last_score = 0, 0.0
    prev_level, timeline, zone_over, events_log = None, [], {}, []
    print("Analysing (this takes a few minutes) ...", flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        if args.seconds and t > args.seconds:
            break
        if cuts and i >= cuts[0]:                           # the UMN video switches camera here
            cuts.pop(0)
            an.reset_motion()

        # ---- people counting (about 5 times per second) ----
        if i % ystep == 0:
            res = yolo.predict(frame, imgsz=640, conf=CONF, classes=[0], verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            counts.append(len(boxes))
            count_s = int(round(float(np.median(counts))))
            det_seq += 1

        # ---- panic motion, zones, trends, alert rules (all in analytics.py) ----
        snap = an.step(frame, t, boxes, count_s, det_seq=det_seq)
        level, title, actions = snap["level"], snap["title"], snap["actions"]
        risk, last_score = (snap["risk"] or 0.0), snap["last_score"]
        for ev in snap["events"]:
            if ev["kind"] == "start":
                events_log.append((t, ev["title"], ev["reason"]))
        for z in snap["zones"]:
            if z["state"] == "OVER_CAPACITY":
                zone_over[z["name"]] = zone_over.get(z["name"], 0) + 1.0 / fps
        timeline.append((t, count_s, last_score, level))
        if level != prev_level:
            print(f"  {t:6.1f} s   {prev_level or 'START':>6s} -> {level:6s}  ({title}, "
                  f"{count_s} people)", flush=True)
            prev_level = level
        if i % int(fps * 20) == 0 and i > 0:
            print(f"  ... {t:5.0f} s of {total_s:.0f} s", flush=True)

        # ---- draw ----
        vw.write(render(frame, boxes, count_s, args.capacity, risk, thr, level, title, actions,
                        scale, args.umn, overlay=lambda d, s=snap: draw_overlay(d, s)))
        i += 1

    cap.release()
    vw.release()
    if not timeline:
        sys.exit("No frames were read.")

    # ---------------- summary ----------------
    T_ = np.array([r[0] for r in timeline])
    C_ = np.array([r[1] for r in timeline])
    S_ = np.array([r[2] for r in timeline])
    L_ = np.array([r[3] for r in timeline])
    print("\n================ SUMMARY ================")
    print(f"People in view: average {C_.mean():.1f}, most {C_.max()}")
    for lv in ("LOW", "MEDIUM", "HIGH"):
        print(f"  {lv:6s}: {100 * (L_ == lv).mean():5.1f}% of the time")
    spans, st = [], None
    for k in range(len(L_) + 1):
        hi = k < len(L_) and L_[k] == "HIGH"
        if hi and st is None:
            st = k
        if not hi and st is not None:
            spans.append((T_[st], T_[k - 1]))
            st = None
    print(f"HIGH RISK periods: {len(spans)}")
    for a, b in spans:
        print(f"   {a:6.1f} s to {b:6.1f} s")
    if events_log:
        print("Alert events (why each one fired):")
        for t_, ttl, why in events_log:
            print(f"   {t_:6.1f} s  {ttl}: {why}")
    for name, secs in zone_over.items():
        print(f"Zone '{name}' was over capacity for {secs:.0f} s in total.")
    print("(People counts are approximate; actions are fixed rules.)")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    a1.plot(T_, C_, lw=1)
    a1.axhline(args.capacity, color="gray", ls="--", lw=1, label=f"capacity {args.capacity}")
    a1.set_ylabel("people")
    a1.legend(loc="upper right")
    a2.plot(T_, S_, lw=1)
    a2.axhline(thr, color="gray", ls="--", lw=1, label=f"panic threshold {thr:.2f}")
    for a, b in spans:
        a2.axvspan(a, max(b, a + 0.3), color="red", alpha=0.25)
        a1.axvspan(a, max(b, a + 0.3), color="red", alpha=0.25)
    a2.set_ylim(0, 1)
    a2.set_ylabel("panic risk")
    a2.set_xlabel("seconds")
    a2.legend(loc="upper right")
    a1.set_title(f"{vpath.name}: people and panic risk (red = HIGH RISK)")
    fig.tight_layout()
    png = vpath.with_name(vpath.stem + "_system.png")
    fig.savefig(png, dpi=130)
    print(f"\nSaved: {png.name}")
    print(f"Saved: {out_path.name}")


if __name__ == "__main__":
    main()
