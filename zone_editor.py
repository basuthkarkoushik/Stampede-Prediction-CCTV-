"""
zone_editor.py - draw zones and entry/exit lines on a camera picture (desktop window)

The dashboard has the same editor ("Zones and lines"). Use this one if you only run crowd_live.py.
Both save to zones.json, so zones drawn in one are used by the other.

Usage (VS Code terminal, venv active):
  python zone_editor.py --source 0                          laptop webcam
  python zone_editor.py --source "rtsp://user:pass@192.168.1.64:554/stream1"
  python zone_editor.py --source vid1.mp4                   a video file (first picture is used)

Keys (click inside the window first):
  z            start a ZONE: left-click each corner, then press Enter (or click the first corner again)
  l            start an entry/exit LINE: click its two ends
  f            flip the "in" direction of the last line (the arrow shows which way counts as "in")
  u            undo the last point while drawing
  d            delete the last zone or line
  s            save to zones.json
  q or Esc     quit (it asks to save if there are unsaved changes)
After you finish a shape, type its name and capacity in THIS terminal window (press Enter to keep the default).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from crowd_live import open_source
from zones import ZoneStore, camera_key, KINDS, validate

WIN = "Zone editor"
SHOW_W = 1100


def grab_picture(src):
    cap = open_source(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open {src}")
    ok, frame = False, None
    for _ in range(8 if isinstance(src, int) else 1):          # a webcam needs a moment to adjust
        ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Could not read a picture from this source.")
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    a = ap.parse_args()
    src = int(a.source) if a.source.isdigit() else a.source
    key = camera_key(src)
    store = ZoneStore()
    cur = store.get(key)
    for e in cur["errors"]:
        print("note:", e)
    zones, lines = cur["zones"], cur["lines"]
    img = grab_picture(src)
    h, w = img.shape[:2]
    scale = min(1.0, SHOW_W / w) if w > SHOW_W else SHOW_W / w if w < 640 else 1.0
    base = cv2.resize(img, (int(w * scale), int(h * scale)))
    H, W = base.shape[:2]
    st = dict(mode=None, pts=[], dirty=False)

    def paint():
        v = base.copy()
        for z in zones:
            pts = np.array([[p[0] * W, p[1] * H] for p in z["polygon"]], np.int32)
            layer = v.copy()
            cv2.fillPoly(layer, [pts], (0, 170, 0))
            cv2.addWeighted(layer, 0.2, v, 0.8, 0, dst=v)
            cv2.polylines(v, [pts], True, (0, 208, 96), 2, cv2.LINE_AA)
            cv2.putText(v, f"{z['name']} / {z['capacity']}", (int(pts[0][0]) + 4, int(pts[0][1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        for ln in lines:
            A = (int(ln["a"][0] * W), int(ln["a"][1] * H))
            B = (int(ln["b"][0] * W), int(ln["b"][1] * H))
            cv2.line(v, A, B, (0, 224, 255), 2, cv2.LINE_AA)
            mx, my, dx, dy = (A[0] + B[0]) // 2, (A[1] + B[1]) // 2, B[0] - A[0], B[1] - A[1]
            n, sg = np.hypot(dx, dy) or 1.0, (-1 if ln.get("swap") else 1)
            cv2.arrowedLine(v, (mx, my), (int(mx - dy / n * 30 * sg), int(my + dx / n * 30 * sg)),
                            (0, 224, 255), 2, tipLength=0.4)
            cv2.putText(v, ln["name"], (mx + 6, my), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 224, 255), 2, cv2.LINE_AA)
        for i, p in enumerate(st["pts"]):
            P = (int(p[0] * W), int(p[1] * H))
            cv2.circle(v, P, 7 if i == 0 else 4, (0, 140, 255), -1)
            if i:
                cv2.line(v, (int(st["pts"][i - 1][0] * W), int(st["pts"][i - 1][1] * H)), P, (0, 140, 255), 2)
        msg = {"zone": "ZONE: click corners, Enter to close", "line": "LINE: click the two ends"}.get(
            st["mode"], "z = zone   l = line   f = flip   d = delete last   s = save   q = quit")
        cv2.rectangle(v, (0, 0), (W, 26), (0, 0, 0), -1)
        cv2.putText(v, msg, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, v)

    def ask(prompt, default):
        try:
            t = input(f"{prompt} [{default}]: ").strip()
        except EOFError:
            t = ""
        return t or default

    def finish_zone():
        if len(st["pts"]) < 3:
            print("A zone needs at least 3 corners.")
            return
        name = ask("Zone name", f"Zone {len(zones) + 1}")
        kind = ask(f"Kind ({', '.join(KINDS)})", "other")
        try:
            cap = int(ask("Capacity (people)", "20"))
        except ValueError:
            cap = 0
        z, _, errs = validate([dict(name=name, kind=kind, capacity=cap, polygon=st["pts"])], [])
        if errs:
            print("Not added:", "; ".join(errs))
        else:
            zones.append(z[0])
            st["dirty"] = True
            print(f"Added zone '{z[0]['name']}'. Press s to save.")
        st["mode"], st["pts"] = None, []

    def on_mouse(ev, x, y, *_):
        if ev != cv2.EVENT_LBUTTONDOWN or st["mode"] is None:
            return
        p = [x / W, y / H]
        if st["mode"] == "zone":
            if len(st["pts"]) >= 3 and np.hypot((p[0] - st["pts"][0][0]) * W, (p[1] - st["pts"][0][1]) * H) < 14:
                finish_zone()
            else:
                st["pts"].append(p)
        else:
            st["pts"].append(p)
            if len(st["pts"]) == 2:
                name = ask("Line name", f"Line {len(lines) + 1}")
                _, ln, errs = validate([], [dict(name=name, a=st["pts"][0], b=st["pts"][1])])
                if errs:
                    print("Not added:", "; ".join(errs))
                else:
                    lines.append(ln[0])
                    st["dirty"] = True
                    print(f"Added line '{ln[0]['name']}'. Check the arrow: it points toward 'in'. Press f to flip it.")
                st["mode"], st["pts"] = None, []
        paint()

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    print(f"Camera: {key}. {len(zones)} zone(s), {len(lines)} line(s) loaded.")
    paint()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == 255:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        if k in (ord("z"), ord("l")):
            st["mode"], st["pts"] = ("zone" if k == ord("z") else "line"), []
        elif k in (13, 10) and st["mode"] == "zone":
            finish_zone()
        elif k == ord("u") and st["pts"]:
            st["pts"].pop()
        elif k == ord("f") and lines:
            lines[-1]["swap"] = not lines[-1].get("swap")
            st["dirty"] = True
        elif k == ord("d"):
            if st["pts"]:
                st["pts"] = []
            elif lines and (not zones or input("Delete the last line (l) or last zone (z)? ").strip() == "l"):
                lines.pop()
                st["dirty"] = True
            elif zones:
                zones.pop()
                st["dirty"] = True
        elif k == ord("s"):
            try:
                store.save(key, zones, lines, str(a.source) if not str(a.source).startswith(("rtsp", "http")) else "camera")
                st["dirty"] = False
                print(f"Saved {len(zones)} zone(s), {len(lines)} line(s) to zones.json")
            except ValueError as e:
                print("Not saved:", e)
        elif k in (ord("q"), 27):
            if st["dirty"] and ask("Save changes first? (y/n)", "y").lower().startswith("y"):
                store.save(key, zones, lines)
                print("Saved.")
            break
        paint()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
