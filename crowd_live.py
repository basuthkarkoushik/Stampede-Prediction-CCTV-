"""
crowd_live.py - the complete system on a LIVE camera
(laptop webcam, USB camera, or a CCTV / IP camera)

Same as crowd_system.py (count people + detect panic + LOW / MEDIUM / HIGH + suggested actions),
but it runs on a live stream and shows a window.

Usage (VS Code terminal, venv active):
  python crowd_live.py --source 0                                   laptop webcam
  python crowd_live.py --source "rtsp://user:pass@192.168.1.64:554/stream1" --capacity 60
  python crowd_live.py --source vid1.mp4                            a video file played in real time (test)

In the window press  q  or  Esc  to stop.

Options:
  --source S       0 / 1 = webcam number, or an rtsp:// or http:// camera address, or a video file
  --capacity N     how many people this area can safely hold (default 20)
  --threshold X    panic threshold (default: the saved one). Raise it if you get false alerts
  --yolo-fps N     how many times per second to count people (default 3). Lower it on a slow PC
  --imgsz N        YOLO image size (default 640). 480 or 416 is faster
  --record         also save the annotated video to the folder live_recordings
  --no-window      do not open a window (stop with Ctrl+C)
  --no-beep        no warning sound on HIGH RISK
  --seconds N      stop by itself after N seconds
  --no-zones       ignore the zones saved for this camera (draw them with zone_editor.py)
  --track          count people crossing the entry/exit lines (optional person tracking, estimates only)

Every alert saves a picture in the folder live_alerts, a line in live_alerts\\alerts_log.csv and a full
record (zone, rule, reason, status) in live_alerts\\alerts_store.json. Repeated triggers of the same
incident are merged. If the camera stops, freezes or is unusable the window shows RISK UNAVAILABLE,
never LOW.

Honest notes:
  * The panic detector was trained on the 3 UMN cameras only. On your own camera, the people
    COUNT should work, but the PANIC alerts can be wrong (false alarms or misses).
  * Counts are approximate; the actions are fixed rules.
"""
import os
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")   # steadier CCTV streams
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import csv
import time
import argparse
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2
import joblib
from ultralytics import YOLO

import panic_core as pc
from crowd_system import decide, render, CONF, COUNT_SMOOTH, HOLD_SECONDS   # noqa: F401
from analytics import make_analyzer, draw_overlay
from alert_store import AlertStore

HERE = Path(__file__).resolve().parent
from alert_store import ALERT_DIR                      # noqa: E402  (live_alerts folder)
REC_DIR = HERE / "live_recordings"
SAMPLE_EVERY = 1.0 / pc.TARGET_FPS      # panic motion is measured 10 times per second
DISPLAY_WIDTH = 960


def open_source(src):
    if isinstance(src, int) and os.name == "nt":
        return cv2.VideoCapture(src, cv2.CAP_DSHOW)       # faster, steadier on Windows
    return cv2.VideoCapture(src)


class Grabber(threading.Thread):
    """Reads the camera all the time and keeps only the newest frame (so we never fall behind)."""

    def __init__(self, src):
        super().__init__(daemon=True)
        self.src = src
        self.is_file = isinstance(src, str) and Path(src).exists()
        self.cap = open_source(src)
        self.fps = (self.cap.get(cv2.CAP_PROP_FPS) or 25.0) if self.cap.isOpened() else 25.0
        if self.fps < 1 or self.fps > 120:
            self.fps = 25.0
        self.lock = threading.Lock()
        self.frame, self.seq = None, 0
        self.stop_flag = threading.Event()
        self.ended = False
        self.connected = self.cap.isOpened()          # False while the camera is not giving pictures
        self.last_ok = time.time()

    def run(self):
        while not self.stop_flag.is_set():
            t0 = time.time()
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:
                    self.ended = True
                    return
                print("  camera: no picture, trying to reconnect ...", flush=True)
                self.connected = False
                self.cap.release()
                time.sleep(2.0)
                self.cap = open_source(self.src)
                continue
            with self.lock:
                self.frame, self.seq = f, self.seq + 1
            self.connected, self.last_ok = True, time.time()
            if self.is_file:                                  # play a video file at its own speed
                time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    def latest(self):
        with self.lock:
            return self.frame, self.seq


class Counter(threading.Thread):
    """Counts people with YOLO in the background, a few times per second.
    With track=True it uses the Ultralytics tracker instead, so people get short-lived numbers
    (IDs) that are only used to count line crossings. IDs are never saved. Give every stream its
    own model object when tracking, because the tracker keeps its state inside the model."""

    def __init__(self, grab, model, imgsz, fps, track=False, track_fps=8.0):
        super().__init__(daemon=True)
        self.grab, self.model, self.imgsz = grab, model, imgsz
        self.track = bool(track)
        self.period = 1.0 / max(0.5, track_fps if self.track else fps)
        self.det_period = 1.0 / max(0.5, fps)
        self.lock = threading.Lock()
        self.boxes, self.ids, self.count, self.seq = np.zeros((0, 4)), None, 0, 0
        self.counts = deque(maxlen=COUNT_SMOOTH)
        self.track_error = ""
        self.stop_flag = threading.Event()

    def run(self):
        last = -1
        while not self.stop_flag.is_set():
            t0 = time.time()
            f, seq = self.grab.latest()
            if f is None or seq == last:
                time.sleep(0.02)
                continue
            last = seq
            ids = None
            if self.track:
                try:
                    res = self.model.track(f, imgsz=self.imgsz, conf=CONF, classes=[0], persist=True,
                                           tracker="bytetrack.yaml", verbose=False)[0]
                    if res.boxes.id is not None:
                        ids = res.boxes.id.cpu().numpy().astype(int)
                except Exception as e:                       # tracker missing or failed: plain counting
                    self.track_error = f"{type(e).__name__}: {e}"
                    self.track, self.period = False, self.det_period
                    print(f"  tracking is not available ({self.track_error}); using plain counting.", flush=True)
                    continue
            else:
                res = self.model.predict(f, imgsz=self.imgsz, conf=CONF, classes=[0], verbose=False)[0]
            b = res.boxes.xyxy.cpu().numpy()
            with self.lock:
                self.boxes, self.ids, self.seq = b, ids, self.seq + 1
                self.counts.append(len(b))
                self.count = int(round(float(np.median(self.counts))))
            time.sleep(max(0.0, self.period - (time.time() - t0)))

    def get(self):
        with self.lock:
            return self.boxes, self.count

    def get_full(self):
        """-> boxes, track ids (or None), smoothed count, detection number"""
        with self.lock:
            return self.boxes, self.ids, self.count, self.seq


def beep():
    def _b():
        try:
            import winsound
            winsound.Beep(1200, 500)
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=_b, daemon=True).start()


def blank_frame(text="No picture"):
    img = np.full((540, 960, 3), (38, 32, 28), np.uint8)
    cv2.putText(img, text, (40, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (210, 205, 200), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--capacity", type=int, default=20)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--yolo-fps", type=float, default=3.0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-beep", action="store_true")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--no-zones", action="store_true")
    ap.add_argument("--track", action="store_true")
    args = ap.parse_args()

    try:
        det = joblib.load(HERE / "panic_detector.joblib")
        forest, M = det["model"], det["min_run"]
    except Exception as e:
        sys.exit(f"Cannot load panic_detector.joblib ({e}). Run build_detector.py first.")
    thr = args.threshold if args.threshold is not None else det["threshold"]

    src = int(args.source) if args.source.isdigit() else args.source
    grab = Grabber(src)
    if not grab.cap.isOpened():
        sys.exit(f"Cannot open the camera: {args.source}\n"
                 f"  - webcam: try --source 0 or --source 1\n"
                 f"  - CCTV: check the address, user name, password, and that this PC is on the same network")
    live = not grab.is_file
    an, scfg, cam_key, warns = make_analyzer(forest, M, thr, args.capacity, src, live,
                                             use_zones=not args.no_zones, track=args.track or None)
    for msg in warns:
        print("  note:", msg)
    print(f"Source: {args.source} ({cam_key}). {len(an.zrt)} zone(s), {len(an.lines)} line(s). Loading YOLO ...",
          flush=True)
    try:
        yolo = YOLO(args.model)
        if an.tracking:
            yolo = YOLO(args.model)          # its own object: tracker state belongs to this stream only
    except Exception as e:
        sys.exit(f"Cannot load the people counter model {args.model} ({e}).")
    store = AlertStore(cooldown=scfg["cooldown_seconds"])
    if store.warning:
        print("  note:", store.warning)
    grab.start()
    counter = Counter(grab, yolo, args.imgsz, args.yolo_fps, an.tracking, scfg["track_fps"])
    counter.start()

    last_seq, last_new, last_idle = -1, time.time(), 0.0
    last_frame, last_count = None, 0
    prev_level, high_alerts = None, []
    writer, last_write = None, 0.0
    scale = None
    win = "Crowd system  (q = quit)"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_start = time.time()
    print("Running. Press q in the window to stop.\n" if not args.no_window
          else "Running. Press Ctrl+C to stop.\n", flush=True)

    def finish(frame, snap, boxes, count):
        """draw, log events, print level changes, beep, record, show"""
        nonlocal prev_level, writer, last_write, scale
        if scale is None:
            scale = DISPLAY_WIDTH / frame.shape[1]
        risk = snap["risk"] or 0.0
        img = render(frame, boxes, count, args.capacity, risk, thr, snap["level"], snap["title"],
                     snap["actions"], scale, overlay=lambda d: draw_overlay(d, snap))
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for ev in snap["events"]:
            if ev["kind"] == "start":
                a, new = store.raise_event(ev, cam_key, img)
                if new:
                    print(f"  {stamp}   ALERT #{a['id']}  {a['title']}  ({a['reason']})", flush=True)
                    if a["level"] == "HIGH":
                        high_alerts.append(stamp)
                        if not args.no_beep:
                            beep()
            elif ev["kind"] == "update":
                store.touch(cam_key, ev["type"], ev["zone"], ev["score"], ev["occupancy"])
            else:
                store.clear(cam_key, ev["type"], ev["zone"])
        if snap["level"] != prev_level:
            print(f"  {stamp}   {prev_level or 'START':>7s} -> {snap['level']:7s}  ({snap['title']}, "
                  f"{count} people, camera {snap['health']['state']})", flush=True)
            prev_level = snap["level"]
        if args.record and time.time() - last_write >= 0.1:
            if writer is None:
                REC_DIR.mkdir(exist_ok=True)
                rec = REC_DIR / f"live_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                writer = cv2.VideoWriter(str(rec), cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                         (img.shape[1], img.shape[0]))
                print(f"  recording to {rec.name}", flush=True)
            writer.write(img)
            last_write = time.time()
        if not args.no_window:
            cv2.imshow(win, img)

    def key_quit(ms):
        return (not args.no_window) and cv2.waitKey(ms) & 0xFF in (27, ord("q"))

    try:
        while True:
            now = time.time()
            if args.seconds and now - t_start > args.seconds:
                break
            frame, seq = grab.latest()
            got = frame is not None and seq != last_seq
            if got:
                last_seq, last_frame, last_new = seq, frame, now
            if not got:
                if grab.ended:
                    break
                if live and now - last_idle >= 0.5 and (not grab.connected or now - last_new > 1.0):
                    last_idle = now                          # no picture: judge the camera's health
                    base = last_frame if last_frame is not None else blank_frame()
                    snap = an.step(base, now, np.zeros((0, 4)), last_count, connected=grab.connected,
                                   new_frame=False)
                    if snap["level"] == "UNKNOWN":
                        finish(base, snap, np.zeros((0, 4)), 0)
                if key_quit(5):
                    break
                time.sleep(0.005)
                continue
            boxes, ids, count_s, det_seq = counter.get_full()
            last_count = count_s
            snap = an.step(frame, now, boxes, count_s, ids=ids, det_seq=det_seq, connected=grab.connected)
            if an.tracking and counter.track_error:
                snap["tracking"]["note"] = "Tracking failed, plain counting is used: " + counter.track_error
            finish(frame, snap, boxes, count_s)
            if key_quit(1):
                break
    except KeyboardInterrupt:
        pass
    finally:
        grab.stop_flag.set()
        counter.stop_flag.set()
        if writer is not None:
            writer.release()
        grab.cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    mins = (time.time() - t_start) / 60
    print(f"\nStopped after {mins:.1f} minutes. New HIGH RISK alerts: {len(high_alerts)}")
    for a in high_alerts:
        print(f"   {a}")
    for ln in an.lines:
        print(f"   {ln.line['name']}: estimated in {ln.n_in}, out {ln.n_out}")
    if high_alerts:
        print(f"Pictures and log are in: {ALERT_DIR}")


if __name__ == "__main__":
    main()
