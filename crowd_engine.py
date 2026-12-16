"""
crowd_engine.py - the whole pipeline as a background engine for the web dashboard.
(do not run this file directly: run app.py)

It does what crowd_live.py does (count people, measure panic motion, decide LOW / MEDIUM / HIGH,
zones, trends, camera health, alert log), but instead of a window it keeps the newest picture,
the numbers, a history and the alert list, which app.py hands to the browser.
The analysis itself lives in analytics.py and is shared with crowd_live.py and crowd_system.py.
"""
import os
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import time
import threading
from collections import deque
from pathlib import Path

import numpy as np
import cv2
import joblib

import panic_core as pc
import settings
from analytics import make_analyzer, draw_overlay
from alert_store import AlertStore, ALERT_DIR
from crowd_system import render, UMN_CUTS
from crowd_live import Grabber, Counter, DISPLAY_WIDTH
from zones import ZoneStore, camera_key

HERE = Path(__file__).resolve().parent
LEVEL_INDEX = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "UNKNOWN": 3}
HISTORY_POINTS = 1500            # about 6 minutes at 4 points per second
WEIGHTS = "yolov8n.pt"
NO_BOXES = np.zeros((0, 4))
IDLE_ACTIONS = ["No action needed", "Keep monitoring"]


def placeholder_jpeg(text, size=(960, 540)):
    img = np.full((size[1], size[0], 3), (38, 32, 28), np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(img, text, ((size[0] - tw) // 2, (size[1] + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (210, 205, 200), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


class Engine:
    def __init__(self):
        self.forest, self.M, self.model_error = None, 3, ""
        self.default_threshold = 0.55
        try:
            det = joblib.load(HERE / "panic_detector.joblib")
            self.forest, self.M = det["model"], det["min_run"]
            self.default_threshold = float(det["threshold"])
        except Exception as e:                       # the dashboard still opens and explains the problem
            self.model_error = f"Cannot load panic_detector.joblib ({e}). Run build_detector.py first."
        self.zone_store = ZoneStore()
        self.store = AlertStore(cooldown=settings.load()[0]["cooldown_seconds"])
        self.yolo = None
        self.cond = threading.Condition()
        self.thread = None
        self.stop_flag = threading.Event()
        self.frame_id = 0
        self.jpeg = placeholder_jpeg("Pick a source and press Start")
        self.raw = None                              # newest raw picture (used by the zone editor)
        self.raw_key = ""
        self.t0 = time.time()
        self.history = deque(maxlen=HISTORY_POINTS)
        self.run_alerts = self.beeps = 0
        self.state = {}
        self._reset_state("idle", "Pick a source and press Start.")

    # ------------------------------------------------------------------ state
    def _reset_state(self, status, message, capacity=20, threshold=None):
        with self.cond:
            self.state = dict(status=status, message=message, notice="", people=0, capacity=capacity,
                              density=0.0, frame_density=0.0, risk=0.0, risk_available=True,
                              threshold=self.default_threshold if threshold is None else threshold,
                              level="LOW", title="NORMAL", actions=list(IDLE_ACTIONS),
                              elapsed=0.0, source="", camera_key="", zones=[], lines=[],
                              health=dict(state="CONNECTED", detail="", usable=True),
                              trend=dict(risk="collecting", occupancy="collecting", risk_change=0, occupancy_change=0),
                              early_warning=dict(active=False, reasons=[]),
                              tracking=dict(requested=False, active=False, note=""))

    def _set(self, **kw):
        with self.cond:
            self.state.update(kw)

    def get_state(self):
        with self.cond:
            s = dict(self.state)
            s["alerts"] = self.run_alerts
            s["beeps"] = self.beeps
            s["running"] = self.thread is not None and self.thread.is_alive()
            s["default_threshold"] = self.default_threshold
            s["open_alerts"] = sum(1 for a in self.store.list() if a["status"] != "resolved")
            return s

    def get_history(self, seconds=150):
        with self.cond:
            pts = list(self.history)
        if not pts:
            return []
        last = pts[-1][0]
        return [p for p in pts if p[0] >= last - seconds]

    def get_alerts(self):
        return self.store.list()

    def snapshot_jpeg(self, key):
        """newest raw picture if this camera is running now, else None"""
        with self.cond:
            if self.raw is not None and self.raw_key == key and self.thread is not None and self.thread.is_alive():
                ok, buf = cv2.imencode(".jpg", self.raw, [cv2.IMWRITE_JPEG_QUALITY, 90])
                return buf.tobytes() if ok else None
        return None

    # ------------------------------------------------------------------ video feed
    def frames(self):
        """Yields JPEG pictures for the browser (multipart stream)."""
        last = -1
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.frame_id != last, timeout=1.0)
                fid, jpg = self.frame_id, self.jpeg
            last = fid
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")

    def _show(self, text):
        with self.cond:
            self.jpeg = placeholder_jpeg(text)
            self.frame_id += 1
            self.cond.notify_all()

    def _publish(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.frame_id += 1
                self.cond.notify_all()

    # ------------------------------------------------------------------ control
    def start(self, cfg):
        """cfg: source, umn, capacity, threshold, loop, imgsz, yolo_fps, label, [track], [use_zones]"""
        self.stop()
        self.stop_flag = threading.Event()
        with self.cond:
            self.history.clear()
            self.run_alerts = self.beeps = 0
            self.raw = None
        self._reset_state("loading", "Starting ...", cfg["capacity"], cfg["threshold"])
        self._show("Starting ...")
        self._set(source=str(cfg.get("label", cfg["source"])), camera_key=camera_key(cfg["source"]))
        self.thread = threading.Thread(target=self._run, args=(cfg, self.stop_flag), daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread is not None and self.thread.is_alive():
            self.stop_flag.set()
            self.thread.join(timeout=8)
        self.thread = None

    def _run(self, cfg, stop_flag):
        try:
            if self.forest is None:
                raise RuntimeError(self.model_error)
            if self.yolo is None:
                self._set(status="loading", message="Loading the people counter ...")
                try:
                    from ultralytics import YOLO
                    self.yolo = YOLO(WEIGHTS)
                except Exception as e:
                    raise RuntimeError(f"Cannot load the people counter ({WEIGHTS}): {e}. Put yolov8n.pt in this "
                                       f"folder, or connect to the internet once so it can download.")
            self.t0 = time.time()
            while not stop_flag.is_set():
                ended = self._one_pass(cfg, stop_flag)
                if not (ended and cfg.get("loop")):
                    break
            if stop_flag.is_set():
                self._set(status="idle", message="Stopped. Pick a source and press Start.")
                self._show("Stopped")
            else:
                self._set(status="finished", message="The video has ended. Press Start to play it again.")
        except Exception as e:                                   # shown in the dashboard
            self._set(status="error", message=str(e))
            self._show("Could not start")

    # ------------------------------------------------------------------ the pipeline
    def _compose(self, frame, snap, thr, scale, capacity, boxes, count, umn):
        return render(frame, boxes, count, capacity, snap["risk"] or 0.0, thr, snap["level"], snap["title"],
                      snap["actions"], scale, umn, panel=False, overlay=lambda d: draw_overlay(d, snap))

    def _handle_events(self, snap, img, camera):
        for ev in snap["events"]:
            if ev["kind"] == "start":
                a, new = self.store.raise_event(ev, camera, img)
                if new:
                    with self.cond:
                        self.run_alerts += 1
                        self.beeps += a["level"] == "HIGH"
            elif ev["kind"] == "update":
                self.store.touch(camera, ev["type"], ev["zone"], ev["score"], ev["occupancy"])
            else:
                self.store.clear(camera, ev["type"], ev["zone"])

    def _one_pass(self, cfg, stop_flag):
        grab = Grabber(cfg["source"])
        if not grab.cap.isOpened():
            raise RuntimeError("Cannot open this source. For a webcam try 0 or 1. For a CCTV camera, "
                               "check the address, user name, password and that this PC can reach the camera.")
        live, umn = not grab.is_file, bool(cfg.get("umn"))
        an, scfg, key, warns = make_analyzer(self.forest, self.M, cfg["threshold"], cfg["capacity"], cfg["source"],
                                             live, umn=umn, use_zones=cfg.get("use_zones", True),
                                             track=cfg.get("track"), zone_store=self.zone_store)
        self.store.cooldown = scfg["cooldown_seconds"]
        if self.store.warning:
            warns.append(self.store.warning)
        model, note = self.yolo, ""
        if an.tracking:
            try:
                from ultralytics import YOLO
                model = YOLO(WEIGHTS)             # its own object: tracker state belongs to this stream only
            except Exception as e:
                an.tracking, model, note = False, self.yolo, f"Tracking is not available ({e}); plain counting is used."
        grab.start()
        counter = Counter(grab, model, cfg["imgsz"], cfg["yolo_fps"], an.tracking, scfg["track_fps"])
        counter.start()
        self._set(status="running", message="", notice=" ".join(warns[:3]), camera_key=key)

        capacity, thr = cfg["capacity"], cfg["threshold"]
        cuts = list(UMN_CUTS) if umn else []
        last_seq, last_new, last_idle, last_hist = -1, time.time(), 0.0, 0.0
        last_frame, last_count, zver, scale = None, 0, self.zone_store.version, None
        try:
            while not stop_flag.is_set():
                now = time.time()
                if self.zone_store.version != zver:        # zones were edited while running
                    zver = self.zone_store.version
                    zc = self.zone_store.get(key)
                    an.set_zones(zc["zones"], zc["lines"])
                frame, seq = grab.latest()
                got = frame is not None and seq != last_seq
                if got:
                    last_seq, last_frame, last_new = seq, frame, now
                    with self.cond:
                        self.raw, self.raw_key = frame, key
                if not got:
                    if grab.ended:
                        break
                    if live and now - last_idle >= 0.5 and (not grab.connected or now - last_new > 1.0):
                        last_idle = now
                        base = last_frame if last_frame is not None else np.full((540, 960, 3), 40, np.uint8)
                        if scale is None:
                            scale = DISPLAY_WIDTH / base.shape[1]
                        snap = an.step(base, now, NO_BOXES, last_count, connected=grab.connected, new_frame=False)
                        if snap["level"] == "UNKNOWN":
                            self._publish(self._compose(base, snap, thr, scale, capacity, NO_BOXES, 0, umn))
                            self._push(snap, now, key, "")
                            self._handle_events(snap, None, key)
                    time.sleep(0.01)
                    continue
                if scale is None:
                    scale = DISPLAY_WIDTH / frame.shape[1]
                if cuts and seq - 1 >= cuts[0]:                # the UMN video switches camera here
                    cuts.pop(0)
                    an.reset_motion()

                boxes, ids, count_s, det_seq = counter.get_full()
                last_count = count_s
                snap = an.step(frame, now, boxes, count_s, ids=ids, det_seq=det_seq, connected=grab.connected)
                tr_note = note or (("Tracking failed, plain counting is used: " + counter.track_error)
                                   if (an.tracking and counter.track_error) else "")
                snap["tracking"] = dict(requested=an.tracking, active=bool(an.tracking and counter.track),
                                        note=tr_note)
                img = self._compose(frame, snap, thr, scale, capacity, boxes, count_s, umn)
                self._handle_events(snap, img, key)
                self._push(snap, now, key, "")
                if snap["risk_available"] and now - last_hist >= 0.25:
                    last_hist = now
                    with self.cond:
                        self.history.append([round(now - self.t0, 2), int(count_s), round(snap["risk"], 3),
                                             LEVEL_INDEX[snap["level"]]])
                self._publish(img)
        finally:
            grab.stop_flag.set()
            counter.stop_flag.set()
            counter.join(timeout=3)          # let a running YOLO call finish before anything else uses it
            grab.join(timeout=2)
            grab.cap.release()
        return grab.ended

    def _push(self, snap, now, key, _):
        ok = snap["risk_available"]
        self._set(people=snap["people"], density=round(snap["density"], 3) if ok else None,
                  frame_density=round(snap["frame_density"], 3) if ok else None,
                  risk=round(snap["risk"], 3) if ok else None, risk_available=ok, level=snap["level"],
                  title=snap["title"], actions=snap["actions"], elapsed=round(now - self.t0, 1),
                  zones=snap["zones"], lines=snap["lines"], health=snap["health"], trend=snap["trend"],
                  early_warning=snap["early_warning"], tracking=snap["tracking"], camera_key=key)
