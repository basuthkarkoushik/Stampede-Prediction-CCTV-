"""
alert_store.py - the alert log with an operator workflow (acknowledge / resolve / note)

Storage (no database): live_alerts/alerts_store.json holds every alert; each new alert also gets
a picture and a line in the old live_alerts/alerts_log.csv, exactly as before.

An alert records: time, camera, zone, level, panic score, capacity used, the rule that fired,
a short reason and the suggested actions (labelled as fixed rules).

De-duplication: one continuing incident makes ONE alert. If the same kind of alert (same camera,
type and zone) fires again while it is still open, or within the cooldown after it ended,
the new trigger is merged into the existing alert (its repeat counter goes up).
An alert that the operator has resolved is never reopened; a new trigger makes a new alert.
"""
import csv
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ALERT_DIR = HERE / "live_alerts"
STATUSES = ("open", "acknowledged", "resolved")


class AlertStore:
    def __init__(self, folder=ALERT_DIR, cooldown=60.0):
        self.dir = Path(folder)
        self.path = self.dir / "alerts_store.json"
        self.cooldown = float(cooldown)
        self.lock = threading.RLock()
        self.alerts = []
        self.warning = ""
        self._load()

    # ---------------------------------------------------------------- file
    def _load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.alerts = data["alerts"] if isinstance(data, dict) else []
            for a in self.alerts:
                a["active"] = False                       # nothing is ongoing after a restart
        except Exception as e:
            try:
                os.replace(self.path, self.path.with_suffix(".bad.json"))
            except OSError:
                pass
            self.alerts = []
            self.warning = f"alerts_store.json was damaged ({e}); it was moved aside."

    def _save(self):
        self.dir.mkdir(exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"alerts": self.alerts}, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    # ---------------------------------------------------------------- raise / update / clear
    def raise_event(self, ev, camera, image=None, now=None):
        """ev: dict from StreamAnalyzer ('type','zone','level','title','reason','rule','score',
        'occupancy','people','threshold','actions'). -> (alert, is_new)"""
        now = time.time() if now is None else now
        with self.lock:
            for a in reversed(self.alerts):
                if (a["camera"], a["type"], a["zone"]) != (camera, ev["type"], ev.get("zone")):
                    continue
                if a["status"] == "resolved":
                    break
                if a["active"] or now - a["last_seen_ts"] < self.cooldown:
                    a.update(active=True, last_seen_ts=now, repeats=a["repeats"] + 1,
                             peak_score=max(a["peak_score"], ev["score"]),
                             peak_occupancy=max(a["peak_occupancy"], ev["occupancy"]))
                    self._save()
                    return dict(a), False
                break
            stamp = datetime.fromtimestamp(now)
            picture = ""
            if image is not None:
                self.dir.mkdir(exist_ok=True)
                picture = f"alert_{stamp.strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
                cv2.imwrite(str(self.dir / picture), image)
            alert = dict(
                id=(max((a["id"] for a in self.alerts), default=0) + 1),
                time=stamp.strftime("%Y-%m-%d %H:%M:%S"), clock=stamp.strftime("%H:%M:%S"),
                camera=camera, type=ev["type"], zone=ev.get("zone"), zone_name=ev.get("zone_name"), level=ev["level"], title=ev["title"],
                score=round(float(ev["score"]), 3), occupancy=round(float(ev["occupancy"]), 3),
                people=int(ev.get("people", 0)), threshold=ev.get("threshold"),
                rule=ev.get("rule", ""), reason=ev.get("reason", ""),
                actions=list(ev.get("actions", [])), actions_basis="fixed rules (not learned)",
                picture=picture, status="open", active=True, repeats=1,
                last_seen_ts=now, peak_score=round(float(ev["score"]), 3),
                peak_occupancy=round(float(ev["occupancy"]), 3),
                ack_time="", resolved_time="", note="", history=[])
            self.alerts.append(alert)
            self._save()
            self._legacy_csv(alert)
            return dict(alert), True

    def _legacy_csv(self, a):
        """the original 5-column log, so older scripts and habits keep working"""
        log = self.dir / "alerts_log.csv"
        new_file = not log.exists()
        try:
            with open(log, "a", newline="") as fh:
                wr = csv.writer(fh)
                if new_file:
                    wr.writerow(["time", "alert", "people", "panic_risk", "picture"])
                wr.writerow([a["time"], a["title"], a["people"], f"{a['score']:.2f}", a["picture"]])
        except OSError:
            pass

    def touch(self, camera, type_, zone, score, occupancy, now=None):
        now = time.time() if now is None else now
        with self.lock:
            for a in reversed(self.alerts):
                if a["active"] and (a["camera"], a["type"], a["zone"]) == (camera, type_, zone):
                    a["last_seen_ts"] = now
                    a["peak_score"] = round(max(a["peak_score"], float(score)), 3)
                    a["peak_occupancy"] = round(max(a["peak_occupancy"], float(occupancy)), 3)
                    return

    def clear(self, camera, type_, zone, now=None):
        now = time.time() if now is None else now
        with self.lock:
            for a in reversed(self.alerts):
                if a["active"] and (a["camera"], a["type"], a["zone"]) == (camera, type_, zone):
                    a["active"], a["last_seen_ts"] = False, now
                    self._save()
                    return

    # ---------------------------------------------------------------- operator workflow
    def set_status(self, alert_id, status, note=""):
        if status not in STATUSES:
            raise ValueError("status must be open, acknowledged or resolved")
        with self.lock:
            for a in self.alerts:
                if a["id"] == alert_id:
                    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    a["status"] = status
                    if status == "acknowledged" and not a["ack_time"]:
                        a["ack_time"] = stamp
                    if status == "resolved":
                        a["resolved_time"] = stamp
                        if not a["ack_time"]:
                            a["ack_time"] = stamp
                    note = (note or "").strip()[:500]
                    if note:
                        a["note"] = note
                    a["history"].append(dict(time=stamp, status=status, note=note))
                    self._save()
                    return dict(a)
        raise KeyError("No alert with that number.")

    def list(self, limit=200):
        with self.lock:
            return [dict(a) for a in self.alerts[-limit:]]

    def to_csv(self):
        cols = ["id", "time", "camera", "type", "zone_name", "level", "title", "score", "occupancy", "people",
                "threshold", "rule", "reason", "actions", "actions_basis", "repeats", "status", "ack_time",
                "resolved_time", "note", "picture"]
        import io
        buf = io.StringIO()
        wr = csv.writer(buf)
        wr.writerow(cols)
        with self.lock:
            for a in self.alerts:
                wr.writerow([("; ".join(a[c]) if c == "actions" else a.get(c, "")) for c in cols])
        return buf.getvalue()
