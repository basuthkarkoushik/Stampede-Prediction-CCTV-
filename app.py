"""
app.py - the web dashboard for the crowd safety project

Run (VS Code terminal, venv active):
  python app.py                  opens http://127.0.0.1:5000 in your browser
  python app.py --host 0.0.0.0   also lets other devices on the same Wi-Fi open it
  python app.py --port 8000

Needs one extra package:  pip install flask

New in this version: zones (draw them in the page), alert acknowledge / resolve, camera health,
trends, optional entry/exit counting, a Settings window. See README.md.
Put videos in this folder (or upload them in the page) and pick them in the dashboard.
"""
import argparse
import socket
import threading
import webbrowser
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

import settings
from crowd_engine import Engine, ALERT_DIR
from crowd_live import open_source
from zones import camera_key, KINDS

HERE = Path(__file__).resolve().parent
UPLOADS = HERE / "uploads"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SKIP_ENDINGS = ("_system", "_alerts")          # videos this project made itself

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3
engine = Engine()


def list_videos():
    out = []
    for folder, prefix in ((HERE, ""), (UPLOADS, "uploads/")):
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in VIDEO_EXT and not p.stem.endswith(SKIP_ENDINGS):
                out.append({"name": prefix + p.name,
                            "umn": "crowd-activity" in p.name.lower()})
    return out


@app.get("/")
def index():
    return send_from_directory(HERE, "dashboard.html")


@app.get("/video_feed")
def video_feed():
    return Response(engine.frames(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/videos")
def api_videos():
    return jsonify(list_videos())


@app.post("/api/upload")
def api_upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="No file was sent."), 400
    name = secure_filename(f.filename)
    if Path(name).suffix.lower() not in VIDEO_EXT:
        return jsonify(error="Use an .mp4, .avi, .mov, .mkv or .webm video."), 400
    UPLOADS.mkdir(exist_ok=True)
    f.save(UPLOADS / name)
    return jsonify(name="uploads/" + name)


def resolve_source(kind, value):
    """-> (source, umn, label, error)"""
    value = str(value or "").strip()
    if kind == "file":
        videos = {v["name"]: v for v in list_videos()}
        if value not in videos:
            return None, False, "", "That video is not in the list. Refresh the page."
        return str(HERE / value), videos[value]["umn"], value, ""
    if kind == "camera":
        if value.isdigit():
            return int(value), False, "Webcam " + value, ""
        if value.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            return value, False, "Camera", ""
        return None, False, "", "Use 0 for the webcam, or an address starting with rtsp:// or http://"
    return None, False, "", "Unknown source type."


@app.post("/api/start")
def api_start():
    d = request.get_json(silent=True) or {}
    kind = d.get("kind")
    try:
        capacity = max(1, int(d.get("capacity", 20)))
        threshold = min(0.99, max(0.05, float(d.get("threshold", engine.default_threshold))))
    except (TypeError, ValueError):
        return jsonify(error="Capacity and threshold must be numbers."), 400
    source, umn, label, err = resolve_source(kind, d.get("value"))
    if err:
        return jsonify(error=err), 400
    cfg = dict(source=source, umn=umn, capacity=capacity, threshold=threshold,
               loop=bool(d.get("loop")) and kind == "file", imgsz=640, yolo_fps=3.0, label=label)
    if isinstance(d.get("track"), bool):
        cfg["track"] = d["track"]
    engine.start(cfg)
    return jsonify(ok=True)


@app.post("/api/stop")
def api_stop():
    engine.stop()
    engine._reset_state("idle", "Stopped. Pick a source and press Start.")
    return jsonify(ok=True)


@app.get("/api/state")
def api_state():
    return jsonify(engine.get_state())


@app.get("/api/history")
def api_history():
    return jsonify(engine.get_history())


@app.get("/api/alerts")
def api_alerts():
    return jsonify(engine.get_alerts())


@app.post("/api/alerts/<int:alert_id>/status")
def api_alert_status(alert_id):
    d = request.get_json(silent=True) or {}
    try:
        return jsonify(engine.store.set_status(alert_id, str(d.get("status", "")), str(d.get("note", ""))))
    except KeyError as e:
        return jsonify(error=str(e.args[0])), 404
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.get("/api/alerts.csv")
def api_alerts_csv():
    return Response(engine.store.to_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=alerts_report.csv"})


@app.get("/api/settings")
def api_settings():
    return jsonify(settings=settings.schema_for_ui(), warnings=settings.load()[1])


@app.post("/api/settings")
def api_settings_save():
    d = request.get_json(silent=True) or {}
    try:
        settings.save(d.get("values", {}))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(settings=settings.schema_for_ui(), warnings=[], note="Saved. New settings are used the next time you press Start.")


@app.get("/api/zones")
def api_zones_get():
    source, _umn, _label, err = resolve_source(request.args.get("kind"), request.args.get("value"))
    if err:
        return jsonify(error=err), 400
    key = camera_key(source)
    zc = engine.zone_store.get(key)
    return jsonify(key=key, kinds=list(KINDS), zones=zc["zones"], lines=zc["lines"], errors=zc["errors"])


@app.post("/api/zones")
def api_zones_save():
    d = request.get_json(silent=True) or {}
    source, _umn, label, err = resolve_source(d.get("kind"), d.get("value"))
    if err:
        return jsonify(error=err), 400
    try:
        zones, lines = engine.zone_store.save(camera_key(source), d.get("zones", []), d.get("lines", []), label)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(ok=True, zones=len(zones), lines=len(lines))


@app.get("/api/snapshot")
def api_snapshot():
    """One picture from the chosen source, for drawing zones on."""
    source, _umn, _label, err = resolve_source(request.args.get("kind"), request.args.get("value"))
    if err:
        return jsonify(error=err), 400
    jpg = engine.snapshot_jpeg(camera_key(source))        # the running source: use its newest picture
    if jpg is None:
        cap = open_source(source)
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok and isinstance(source, int):            # a webcam needs a moment to adjust
                for _ in range(5):
                    ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            return jsonify(error="Could not get a picture from this source."), 400
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        jpg = buf.tobytes()
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/alerts/<path:name>")
def alert_picture(name):
    return send_from_directory(ALERT_DIR, name)


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    print(f"\nDashboard: {url}")
    if a.host == "0.0.0.0":
        ip = lan_ip()
        if ip:
            print(f"On the same Wi-Fi, other devices can open: http://{ip}:{a.port}")
        print("(Anyone on this network can open it and start sources. Use it only on a network you trust.)")
    print("Press Ctrl+C here to stop.\n")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)
