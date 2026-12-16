"""
settings.py - the project's tunable settings, saved in settings.json (next to this file).

* Every setting has a default, so a missing or damaged settings.json never stops the program.
* Unknown keys are ignored. Wrong types and out-of-range numbers are corrected and reported.
* The dashboard has a Settings window that edits this file. Settings are read when a source is started.
* Everything in the "Local motion" group is a HEURISTIC (a simple rule picked by hand, not learned
  and not validated). Tune it on your own camera.
"""
import json
import os
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS_FILE = HERE / "settings.json"
_lock = threading.Lock()

# key, group, label, type, default, min, max, help
SCHEMA = [
    ("clear_margin", "Alerts", "HIGH clears when score falls below threshold minus", float, 0.10, 0.0, 0.5,
     "Stops HIGH from flickering. HIGH ends only when the smoothed panic score is this far under the threshold."),
    ("hold_seconds", "Alerts", "Keep HIGH at least (seconds)", float, 3.0, 0.0, 60.0,
     "Minimum time HIGH stays on after the last trigger."),
    ("cooldown_seconds", "Alerts", "Alert cooldown (seconds)", float, 60.0, 0.0, 3600.0,
     "A new trigger inside this time after the same kind of alert is merged into it instead of making a new one."),
    ("zone_dwell_seconds", "Alerts", "Zone over-capacity must last (seconds)", float, 5.0, 0.0, 300.0,
     "A zone must stay at or above 100% capacity used this long before an alert is logged."),
    ("level_margin", "Alerts", "MEDIUM release margin", float, 0.05, 0.0, 0.3,
     "OVERCROWDED / RESTLESS release only after the value falls this far below its limit."),

    ("trend_window_s", "Trend", "Trend window (seconds)", float, 20.0, 5.0, 120.0,
     "Rising / steady / falling compares the start and the end of this window."),
    ("trend_risk_delta", "Trend", "Panic score change that counts as a trend", float, 0.08, 0.01, 0.5, ""),
    ("trend_occ_delta", "Trend", "Capacity-used change that counts as a trend", float, 0.10, 0.01, 1.0,
     "0.10 means 10 percentage points of capacity."),
    ("early_risk", "Trend", "Early warning: panic score at least", float, 0.25, 0.0, 1.0,
     "An EARLY WARNING needs a rising panic score above this (and still below the alert threshold)."),
    ("early_occ", "Trend", "Early warning: capacity used at least", float, 0.60, 0.0, 2.0,
     "An EARLY WARNING needs rising capacity used above this (and still below 100%)."),

    ("lm_min_people", "Local motion (heuristic)", "Minimum people in a zone", int, 3, 1, 1000,
     "Local indicators are only judged when at least this many people are in the zone."),
    ("lm_congest_util", "Local motion (heuristic)", "Slow/stopped needs capacity used at least", float, 0.50, 0.0, 2.0, ""),
    ("lm_stop_speed", "Local motion (heuristic)", "Stopped: speed below", float, 0.04, 0.0, 1.0,
     "Speed is in relative motion units (0 to 1, depends on the camera). It is NOT metres per second."),
    ("lm_slow_speed", "Local motion (heuristic)", "Slow: speed below", float, 0.10, 0.0, 1.0, ""),
    ("lm_multi_entropy", "Local motion (heuristic)", "Multidirectional: direction spread at least", float, 0.85, 0.0, 1.0,
     "1.0 = people move in all directions equally, 0 = everyone moves the same way."),
    ("lm_multi_speed", "Local motion (heuristic)", "Multidirectional: speed at least", float, 0.12, 0.0, 1.0, ""),
    ("lm_dwell_s", "Local motion (heuristic)", "A condition must last (seconds)", float, 3.0, 0.0, 60.0,
     "Used to switch a zone warning on and off, so it does not flicker."),
    ("lm_window_flows", "Local motion (heuristic)", "Motion samples averaged", int, 5, 1, 10,
     "How many of the latest 10-per-second motion samples are averaged (5 = half a second)."),

    ("hl_no_frame_s", "Camera health", "No new picture for (seconds) = problem", float, 3.0, 0.5, 120.0, ""),
    ("hl_frozen_s", "Camera health", "Identical pictures for (seconds) = frozen", float, 15.0, 2.0, 3600.0,
     "Live cameras only. A perfectly still, empty scene on a very low-bitrate camera can look frozen: raise this if so."),
    ("hl_dark_mean", "Camera health", "Too dark below brightness", float, 12.0, 0.0, 128.0,
     "0 to 255 scale. Set 0 to switch the dark check off (for example a night camera)."),
    ("hl_bright_mean", "Camera health", "Too bright above brightness", float, 245.0, 128.0, 256.0, ""),
    ("hl_flat_std", "Camera health", "Almost uniform picture below contrast", float, 4.0, 0.0, 64.0,
     "A lens that is covered, or a no-signal screen. Set 0 to switch off."),
    ("hl_blur_var", "Camera health", "Blur warning below sharpness (0 = off)", float, 0.0, 0.0, 1000.0,
     "Off by default: sharpness depends on the scene, so there is no safe default."),

    ("track_enabled", "Entry / exit counting", "Track people (optional)", bool, False, 0, 1,
     "Needed for entry/exit lines. Slower. Estimates only, they can fail in dense crowds."),
    ("track_fps", "Entry / exit counting", "Tracking updates per second", float, 8.0, 1.0, 30.0,
     "Tracking needs more updates per second than plain counting (3)."),
    ("track_line_gap_s", "Entry / exit counting", "Same person counts again after (seconds)", float, 3.0, 0.0, 60.0, ""),
]
DEFAULTS = {k: d for k, _g, _l, _t, d, _lo, _hi, _h in SCHEMA}
_TYPES = {k: t for k, _g, _l, t, _d, _lo, _hi, _h in SCHEMA}
_RANGE = {k: (lo, hi) for k, _g, _l, _t, _d, lo, hi, _h in SCHEMA}


def _coerce(key, value):
    t = _TYPES[key]
    if t is bool:
        if isinstance(value, str):
            value = value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    v = t(value)
    lo, hi = _RANGE[key]
    return t(min(hi, max(lo, v)))


def load():
    """-> (settings dict with every key, [warnings])"""
    out, warns = dict(DEFAULTS), []
    with _lock:
        if not SETTINGS_FILE.exists():
            return out, warns
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("the file must contain a JSON object")
        except Exception as e:
            warns.append(f"settings.json could not be read ({e}). Defaults are used.")
            return out, warns
    for k, v in raw.items():
        if k not in DEFAULTS:
            continue
        try:
            out[k] = _coerce(k, v)
        except (TypeError, ValueError):
            warns.append(f"settings.json: '{k}' has a bad value {v!r}. The default is used.")
    return out, warns


def save(updates):
    """Validate updates (a dict), merge into the saved settings and write settings.json atomically."""
    cur, _ = load()
    for k, v in (updates or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"Unknown setting: {k}")
        try:
            cur[k] = _coerce(k, v)
        except (TypeError, ValueError):
            raise ValueError(f"'{k}' needs a number" if _TYPES[k] is not bool else f"'{k}' needs on/off")
    with _lock:
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        os.replace(tmp, SETTINGS_FILE)
    return cur


def schema_for_ui():
    cur, _ = load()
    return [dict(key=k, group=g, label=l, type=("bool" if t is bool else "int" if t is int else "float"),
                 default=d, min=lo, max=hi, help=h, value=cur[k])
            for k, g, l, t, d, lo, hi, h in SCHEMA]
