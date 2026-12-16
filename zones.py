"""
zones.py - named polygon zones and entry/exit lines, saved per camera in zones.json

* A zone has a name, a kind (entrance, queue, stairs, exit, other), a capacity and a polygon.
  Polygon points are stored as fractions of the picture (0 to 1), so they still fit if the
  camera resolution changes.
* A line (for the optional entry/exit counting) has a name, two end points and a direction flag.
* Zones belong to a camera key: "cam:0" (webcam), "file:vid1.mp4" (video file) or
  "url:host:port/path" (CCTV; the user name and password are NOT saved).
* Malformed entries are skipped and reported; a damaged file is moved aside, never crashes the program.
"""
import json
import math
import os
import re
import threading
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
ZONE_FILE = HERE / "zones.json"
KINDS = ("entrance", "queue", "stairs", "exit", "other")
MAX_ZONES, MAX_LINES = 30, 10
_lock = threading.Lock()


def camera_key(source):
    """webcam number / video path / camera address -> stable key without any password."""
    if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
        return f"cam:{int(source)}"
    s = str(source).strip()
    if re.match(r"^(rtsps?|https?)://", s, re.I):
        u = urlparse(s)
        return f"url:{u.hostname}:{u.port or ''}{u.path}"
    return "file:" + re.split(r"[\\/]", s)[-1]


def _pt(p):
    x, y = float(p[0]), float(p[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("point is not a number")
    return [min(1.0, max(0.0, x)), min(1.0, max(0.0, y))]


def _area(poly):
    a = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2


def validate(zones_raw, lines_raw):
    """-> (zones, lines, errors). Bad entries are dropped and explained."""
    zones, lines, errors, used = [], [], [], set()
    for i, z in enumerate(zones_raw if isinstance(zones_raw, list) else []):
        try:
            name = str(z.get("name", "")).strip()[:40] or f"Zone {i + 1}"
            poly = [_pt(p) for p in z["polygon"]]
            if len(poly) < 3:
                raise ValueError("a zone needs at least 3 points")
            if _area(poly) < 0.0005:
                raise ValueError("the zone is too small or its points are in a line")
            cap = int(z.get("capacity", 0))
            if not 1 <= cap <= 100000:
                raise ValueError("capacity must be 1 to 100000")
            kind = str(z.get("kind", "other")).lower()
            zid = str(z.get("id") or f"z{i + 1}")
            while zid in used:
                zid += "x"
            used.add(zid)
            zones.append(dict(id=zid, name=name, kind=kind if kind in KINDS else "other",
                              capacity=cap, polygon=poly))
        except Exception as e:
            errors.append(f"Zone {i + 1} skipped: {e}")
    if len(zones) > MAX_ZONES:
        errors.append(f"Only the first {MAX_ZONES} zones are used.")
        zones = zones[:MAX_ZONES]
    for i, ln in enumerate(lines_raw if isinstance(lines_raw, list) else []):
        try:
            a, b = _pt(ln["a"]), _pt(ln["b"])
            if math.hypot(a[0] - b[0], a[1] - b[1]) < 0.03:
                raise ValueError("the line is too short")
            lines.append(dict(id=str(ln.get("id") or f"l{i + 1}"),
                              name=str(ln.get("name", "")).strip()[:40] or f"Line {i + 1}",
                              a=a, b=b, swap=bool(ln.get("swap", False))))
        except Exception as e:
            errors.append(f"Line {i + 1} skipped: {e}")
    return zones, lines[:MAX_LINES], errors


class ZoneStore:
    def __init__(self, path=ZONE_FILE):
        self.path = Path(path)
        self.version = 0                         # goes up on every save (lets a running engine reload)
        self.warning = ""

    def _read(self):
        if not self.path.exists():
            return {"version": 1, "cameras": {}}
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(d, dict) or not isinstance(d.get("cameras", {}), dict):
                raise ValueError("unexpected layout")
            d.setdefault("cameras", {})
            return d
        except Exception as e:
            bad = self.path.with_suffix(".bad.json")
            try:
                os.replace(self.path, bad)
            except OSError:
                pass
            self.warning = f"zones.json was damaged ({e}); it was moved to {bad.name} and zones start empty."
            return {"version": 1, "cameras": {}}

    def get(self, key):
        """-> dict(zones, lines, errors, label). Always safe to use."""
        with _lock:
            cam = self._read()["cameras"].get(key, {})
        zones, lines, errors = validate(cam.get("zones", []), cam.get("lines", []))
        return dict(zones=zones, lines=lines, errors=errors, label=cam.get("label", ""))

    def save(self, key, zones_raw, lines_raw, label=""):
        zones, lines, errors = validate(zones_raw, lines_raw)
        if errors and (len(zones) + len(lines)) < (len(zones_raw or []) + len(lines_raw or [])):
            raise ValueError("; ".join(errors))
        with _lock:
            d = self._read()
            if zones or lines:
                d["cameras"][key] = dict(label=label, zones=zones, lines=lines)
            else:
                d["cameras"].pop(key, None)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            self.version += 1
        return zones, lines


def poly_px(poly, w, h):
    return np.array([[p[0] * w, p[1] * h] for p in poly], np.float32)


def point_in_poly(pt, poly_pixels):
    import cv2
    return cv2.pointPolygonTest(poly_pixels.reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), False) >= 0
