# Crowd detection, stampede prediction and impact minimization

Windows, Python 3.11, VS Code, folder `C:\CrowdProject`.
It counts people (YOLOv8n), measures panic motion (optical flow + RandomForest), shows a risk level
(LOW / MEDIUM / HIGH, or UNKNOWN when the camera cannot be trusted) and suggests fixed-rule actions for staff.
Sources: video file, webcam, CCTV over RTSP.

> The RandomForest panic detector, its 11 motion features and the HIGH rule (3 scores in a row at or above
> the threshold) are **unchanged**. Nothing in this upgrade claims better accuracy.

## 1. Set up (Windows)

1. Back up the folder first (copy `C:\CrowdProject` somewhere). Then copy the files from this upgrade over it.
2. In the VS Code terminal, from `C:\CrowdProject`:
   ```
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
   Keep the scikit-learn version that `panic_detector.joblib` was trained with (see `requirements.txt`).
3. `yolov8n.pt` must be in the folder (it already is), or connect to the internet once so Ultralytics can download it.

## 2. Run

| What | Command |
|---|---|
| Web dashboard | `start_dashboard.bat` or `python app.py` (opens http://127.0.0.1:5000) |
| Live window (webcam / CCTV) | `python crowd_live.py --source 0` or `--source "rtsp://user:pass@192.168.1.64:554/stream1" --capacity 60` |
| Video file to annotated video | `python crowd_system.py vid1.mp4 --capacity 40` |
| Draw zones in a desktop window | `python zone_editor.py --source 0` |
| Evaluate the panic detector | `python evaluate.py` (or `--quick`) |
| Automated checks | `python -m unittest discover -s tests -v` |

New options: `crowd_live.py --no-zones --track`, `crowd_system.py --no-zones`.

## 3. Zones and capacity

A **zone** is a named polygon (entrance, queue, stairs, exit, other) with its own capacity.

* **Draw in the dashboard:** choose the source, press **Zones and lines**. A picture from the source appears
  (for a running camera it is the newest picture). Press *Draw a zone*, click the corners, click the first corner
  again to close it. Set the name, kind and capacity, then **Save**. A running source picks up saved zones at once.
* **Draw on the desktop:** `python zone_editor.py --source ...` (keys are listed at the top of the file).
* Zones are saved per camera in `zones.json`, as fractions of the picture, so they survive a resolution change.
  The key is `cam:0` for a webcam, `file:<name>` for a video and `url:host:port/path` for CCTV.
  **Camera passwords are never saved.**
* People are assigned to zones by the **foot point** (bottom centre of the box). Overlapping zones both count the person.
* Zone numbers are **capacity used** = people in the zone / capacity you typed. This is **not people per square metre**;
  that would need a real camera-to-floor calibration, which this project does not have.
* **No zones configured = old behaviour:** the whole-frame count over the *Area capacity* field.
  **With zones**, the MEDIUM/HIGH rules use the **busiest zone's** capacity used, and the *Area capacity* field is not used for the level.
  The whole-frame people count is still shown.
* Damaged or malformed zone settings are skipped with a message; `zones.json` is never allowed to stop the program.

## 4. What each indicator means

| Indicator | Meaning | How it is made | Status |
|---|---|---|---|
| **Risk level** LOW / MEDIUM / HIGH | Same fixed rules as before | RandomForest panic score + capacity used | unchanged |
| **Panic score** | 0 to 1, whole picture | RandomForest on 11 motion features | the validated part (see section 8) |
| **Capacity used** (per zone) | people / capacity | foot points inside the polygon, median of 5 counts | counts are approximate |
| **Local motion** (per zone) | `Stopped`, `Slow`, `Multidirectional` | simple rules on optical flow *inside the zone's people boxes* | **heuristic, not validated, not the panic score** |
| **Trend** | rising / steady / falling | start vs. end of the last 20 s | simple rule |
| **Early warning** | a rising trend that is still below the alert level | panic score rising above 0.25, or capacity used rising above 60% | **not a prediction of a future time** |
| **Camera health** | connected / low image quality / stale (frozen) / disconnected | see section 6 | shown separately from risk |
| **Entry / exit counts** | people crossing a drawn line | optional tracking | **estimates**, can fail in dense crowds |

**Local motion** is shown with the numbers that caused it, for example
*"Slow: average motion 0.07 is below 0.10 with 8 people (80% of capacity used)"*.
Speed is in **relative units** (0 to 1) that depend on the camera angle and distance. It is **not metres per second**.
The rules (settings `lm_*`): *Stopped* = speed below 0.04, *Slow* = below 0.10, both only with at least 3 people in the zone and at least 50% capacity used;
*Multidirectional* = direction spread at least 0.85 while speed is at least 0.12. A condition must last 3 s to switch a warning on or off.
These starting values are guesses: tune them on your own camera (Settings window). The RandomForest is **not** applied to zone features, because it was not trained or tested for that.

## 5. Stable alerts, cooldown, and the alert log

* **Enter HIGH:** unchanged, the last 3 panic scores are all at or above the threshold.
* **Leave HIGH:** only when the smoothed score is below `threshold - 0.10` **and** at least 3 s have passed since the last trigger. This stops flicker.
  MEDIUM "overcrowded" and "restless" also have a release margin (5 points).
* **Zone alerts** (MEDIUM): a zone at 100% or more for 5 s; slow/stopped movement in a zone.
* **One incident = one alert.** The same kind of alert (same camera, type and zone) that fires again while it is open, or within
  the **cooldown (default 60 s)** after it ended, is merged into the existing alert (its repeat counter goes up).
  An alert the operator has **resolved** is never reopened; a new trigger makes a new alert.
* **Each alert records:** time, camera, zone (if any), level, panic score, capacity used, people, the **rule or threshold** that fired,
  a short **reason**, suggested actions (labelled *fixed rules, not learned*) and a picture.
* **Response workflow:** in the dashboard open *Respond* on an alert, optionally type a note, press **Acknowledge** or **Resolve**.
* **Storage (no database):** `live_alerts\alerts_store.json` (full records, with status and notes), `live_alerts\alerts_log.csv` (the old 5-column log,
  still written), pictures as before. **Download CSV** in the dashboard gives a full report. Alerts are kept between runs.
* The dashboard beeps only for a **new HIGH** alert.

## 6. Camera health

Health is judged separately from crowd risk. If the picture cannot be trusted, **risk is UNKNOWN, never LOW**
(the band turns grey, the picture is dimmed and the advice says to check the camera and send someone to look).

| State | When | Risk shown |
|---|---|---|
| `DISCONNECTED` | the camera gives no pictures and the program is reconnecting (live sources) | UNKNOWN |
| `STALE` | no new picture for 3 s, or pixel-identical pictures for 15 s (frozen) (live sources) | UNKNOWN |
| `LOW_QUALITY` | picture almost black (mean brightness < 12), washed out (> 245) or almost uniform (contrast < 4) for 2 s | UNKNOWN |
| `CONNECTED` | everything else | normal |

Limits: *Frozen* detection compares pixels, so a perfectly still, empty scene from a very low-bitrate camera can look frozen; raise `hl_frozen_s` if that happens.
A genuinely dark night camera may trigger the dark check; set `hl_dark_mean` to 0 to switch it off. A blur check exists (`hl_blur_var`) but is **off by default**
because sharpness depends on the scene and there is no safe default. Video files are only checked for image quality, never for "stale".
When a feed returns, motion measurement restarts from scratch.

## 7. Optional entry/exit counting

Switch on *Track entries / exits* (dashboard) or `--track` (live), and draw a line in *Zones and lines*. The arrow on the line shows which way counts as **in**
(tick *reverse "in" direction* to flip it). It uses the Ultralytics tracker (`bytetrack.yaml`). Each running source gets its **own** model object, so tracker
state is never shared between streams. Track numbers are kept in memory for a few seconds and **never saved**; no identities are stored.
Plain detection counting keeps working, and is used automatically if tracking cannot start (for example `lap` missing; the dashboard says so).
Tracking runs about 8 times per second (setting `track_fps`), so it is slower than plain counting (3 per second).
Crossing counts are **estimates**: people can be missed or counted twice in dense crowds.

## 8. Evaluation (`evaluate.py`)

```
python evaluate.py              full run on Crowd-Activity-All.avi at 128 px (the deployed setup, several minutes)
python evaluate.py --quick      uses umn_clips.npz (64 px, already saved). Fast, but NOT the deployed setup
python evaluate.py --yolo-bench 100    also times the people counter
```
It writes `evaluation_report.md` and `evaluation_results.json` with, for **new events** and for a **new camera** (a whole camera held out):
event recall (95% interval), false alerts per minute of calm footage (95% interval and raw counts), detection delay after the labelled start,
AUC, and processing FPS (full mode). The alert rule is chosen **only on training footage** (nested), never on the held-out footage.

Labels used are your existing ones: `umn_frame_labels.npy` (per frame, from `umn_labels.py`) and the camera cuts `1453, 5596`.
The clips are identical to `train_umn.py`'s (checked by the tests). Nothing is invented.

**What the data cannot support:** one video, 11 events, 3 cameras, about 3.6 minutes of calm footage. A held-out camera test trains on only 2 cameras.
**Detection lead time before a panic cannot be measured** (labels mark the panic itself, not a precursor), so only delay after the labelled start is reported.
The zone indicators, trends, early warnings and health checks have **no labels** and are not evaluated.
For a stronger claim you need labelled footage from more cameras (ideally the deployment cameras) with start and end frames of each event, and hours of calm footage.

## 9. Settings

`settings.json` (created when you press Save in the dashboard's **Settings** window; every key has a default, bad values are corrected and reported).
Settings are read when a source is started. Groups: Alerts (clear margin, hold time, cooldown, zone dwell), Trend, Local motion (heuristic),
Camera health, Entry/exit counting. The window shows each default and a short explanation.

## 10. Limitations (kept from before, plus new ones)

* The panic detector was trained on the UMN video (3 fixed cameras). Results there do **not** show reliability on an unseen camera; panic alerts on other cameras can be wrong.
  People counting works on any camera but is approximate.
* The alert rule in `build_detector.py` was tuned on the same predictions it reports, so those numbers are slightly optimistic. `evaluate.py` removes that bias.
* Suggested actions are **fixed rules**, not learned.
* Zone local-motion rules, trends, early warnings and camera-health checks are heuristics that have not been tested on labelled data.
* Capacity used depends on the capacity number you type and on how well people are detected.

## 11. Files

**New:** `analytics.py` (all per-stream logic, shared), `rules.py` (the fixed rules, moved out of `crowd_system.py`), `zones.py`, `settings.py`,
`alert_store.py`, `zone_editor.py`, `evaluate.py`, `tests\test_core.py`, `requirements.txt`, this README.
**Changed:** `app.py`, `crowd_engine.py`, `crowd_live.py`, `crowd_system.py` (still exports `decide`, `render` and the same constants), `dashboard.html`.
**Unchanged:** `panic_core.py`, `build_detector.py`, `detect_demo.py`, `train_*.py`, `umn_*.py`, `inspect_sources.py`, `start_dashboard.bat`.
**Created at run time:** `zones.json`, `settings.json`, `live_alerts\alerts_store.json`, `eval_features_128.npz`, `evaluation_report.md`, `evaluation_results.json`.

## 12. Troubleshooting

* *Dashboard says it cannot load `panic_detector.joblib`:* run `python build_detector.py` (needs `Crowd-Activity-All.avi`).
* *Tracking unavailable:* `pip install lap`, or leave tracking off. The dashboard shows the reason.
* *Camera shows RISK UNAVAILABLE:* see section 6; check the address, user name, password and network.
* *`zones.json` damaged:* it is moved to `zones.bad.json` and zones start empty; draw them again.
