"""
analytics.py - everything that happens to ONE video stream, shared by the dashboard
(crowd_engine.py), the live window (crowd_live.py) and the video-file script (crowd_system.py).

  StreamAnalyzer.step(frame, now, boxes, count, ...) -> a snapshot dict

What it does
  1. Camera health: connected / disconnected / stale (frozen) / low image quality.
     If the picture is unusable, risk is UNKNOWN. It is never shown as LOW.
  2. Panic motion: same method as before (optical flow, 11 features, RandomForest,
     3 scores in a row to enter HIGH). New: HIGH has a separate, lower "clear" limit
     so it does not flicker.
  3. Zones: people are assigned to zones by their foot point; "capacity used" per zone.
  4. Local motion per zone (HEURISTICS, separate from the RandomForest score).
  5. Trends: occupancy and panic score rising / steady / falling, and "early warning".
  6. Optional entry/exit line crossings (needs person tracking).
  7. Alert events (start / update / clear) for the alert log. De-duplication is done in alert_store.py.

Honest notes
  * The RandomForest panic score is computed on the whole frame only. Local motion indicators
    are simple rules and are NOT validated. They are shown separately and never mixed into the score.
  * "Capacity used" is people divided by a number the operator typed. It is not people per square metre.
  * "Early warning" means a rising trend, not a prediction of a future time.
"""
import math
from collections import deque

import numpy as np
import cv2

import panic_core as pc
from rules import decide, WATCH_AT, CROWDED, FULL, UNKNOWN_ACTIONS
from zones import poly_px, point_in_poly

SAMPLE_EVERY = 1.0 / pc.TARGET_FPS          # panic motion is measured 10 times per second
COUNT_SMOOTH = 5


# ====================================================================== small helpers
class Latch:
    """Turns on at >= enter and off again only below enter - margin (stops flicker)."""

    def __init__(self, enter, margin):
        self.enter, self.margin, self.on = enter, margin, False

    def update(self, v):
        if self.on:
            if v < self.enter - self.margin:
                self.on = False
        elif v >= self.enter:
            self.on = True
        return self.on


class Debounce:
    """A condition must hold for on_s seconds to switch on, and be false for off_s to switch off."""

    def __init__(self, on_s, off_s=None):
        self.on_s, self.off_s = on_s, on_s if off_s is None else off_s
        self.on, self.since = False, None

    def update(self, cond, now):
        if bool(cond) == self.on:
            self.since = None
            return self.on
        if self.since is None:
            self.since = now
        if now - self.since >= (self.on_s if cond else self.off_s):
            self.on, self.since = bool(cond), None
        return self.on


class Trend:
    """rising / steady / falling: mean of the last third of the window vs. the first third."""

    def __init__(self, window, delta):
        self.window, self.delta, self.buf = window, delta, deque()

    def add(self, t, v):
        self.buf.append((t, float(v)))
        while self.buf and t - self.buf[0][0] > self.window:
            self.buf.popleft()

    def label(self):
        """-> (label, change, first, last); label 'collecting' until enough data"""
        n = len(self.buf)
        if n < 6 or self.buf[-1][0] - self.buf[0][0] < 0.5 * self.window:
            return "collecting", 0.0, 0.0, 0.0
        vals = [v for _, v in self.buf]
        k = max(1, n // 3)
        first, last = float(np.mean(vals[:k])), float(np.mean(vals[-k:]))
        ch = last - first
        return ("rising" if ch >= self.delta else "falling" if ch <= -self.delta else "steady"), ch, first, last


# ====================================================================== camera health
class CameraHealth:
    def __init__(self, cfg, live):
        self.cfg, self.live = cfg, live
        self.t0 = self.last_new = None
        self._prev, self._same_since, self._fz_t = None, None, -9.0
        self._q_t, self._bad_since, self._reasons, self._unusable = -9.0, None, [], False

    def note_frame(self, frame, now):
        self.last_new = now
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.live and now - self._fz_t >= 0.5:
            self._fz_t = now
            small = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
            if self._prev is not None:
                if float(np.abs(small - self._prev).mean()) < 0.005:      # pixel-identical
                    self._same_since = self._same_since if self._same_since is not None else now
                else:
                    self._same_since = None
            self._prev = small
        if now - self._q_t >= 1.0:
            self._q_t = now
            self._quality(g, now)

    def _quality(self, g, now):
        c, small = self.cfg, cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
        mean, std = float(small.mean()), float(small.std())
        reasons, unusable = [], False
        if c["hl_dark_mean"] > 0 and mean < c["hl_dark_mean"]:
            reasons.append("the picture is very dark")
            unusable = True
        if mean > c["hl_bright_mean"]:
            reasons.append("the picture is washed out (too bright)")
            unusable = True
        if c["hl_flat_std"] > 0 and std < c["hl_flat_std"]:
            reasons.append("the picture is almost uniform (lens covered or no signal?)")
            unusable = True
        if c["hl_blur_var"] > 0 and float(cv2.Laplacian(small, cv2.CV_32F).var()) < c["hl_blur_var"]:
            reasons.append("the picture looks blurred")
        self._reasons, self._unusable = reasons, unusable
        self._bad_since = (self._bad_since if self._bad_since is not None else now) if reasons else None

    def state(self, now, connected=True):
        """-> dict(state, detail, usable)   state: CONNECTED / LOW_QUALITY / STALE / DISCONNECTED"""
        c = self.cfg
        if self.t0 is None:
            self.t0 = now
        if self.live:
            if not connected:
                return dict(state="DISCONNECTED", usable=False,
                            detail="No picture from the camera. The program keeps trying to reconnect.")
            silent = now - (self.last_new if self.last_new is not None else self.t0)
            if silent > c["hl_no_frame_s"]:
                return dict(state="STALE", usable=False, detail=f"No new picture for {silent:.0f} s.")
            if self._same_since is not None and now - self._same_since >= c["hl_frozen_s"]:
                return dict(state="STALE", usable=False,
                            detail=f"The picture has not changed for {now - self._same_since:.0f} s (frozen).")
        if self._bad_since is not None and now - self._bad_since >= 2.0:
            return dict(state="LOW_QUALITY", usable=not self._unusable,
                        detail=("Low image quality: " + "; ".join(self._reasons) + "."
                                + ("" if not self._unusable else " Risk cannot be judged.")))
        return dict(state="CONNECTED", usable=True, detail="")


# ====================================================================== entry / exit lines
class LineCounter:
    """Counts tracked people crossing a virtual line. Estimates only. Track IDs live in memory
    only for a few seconds and are never saved."""

    def __init__(self, line, min_gap):
        self.line, self.min_gap = line, min_gap
        self.n_in = self.n_out = 0
        self.seen = {}                       # track id -> (point, side, time_seen, time_last_counted)

    def update(self, ids, feet, now, w, h):
        a = (self.line["a"][0] * w, self.line["a"][1] * h)
        b = (self.line["b"][0] * w, self.line["b"][1] * h)
        dx, dy = b[0] - a[0], b[1] - a[1]
        for tid, p in zip(ids, feet):
            side = dx * (p[1] - a[1]) - dy * (p[0] - a[0])
            side = 0 if abs(side) < 1e-6 else (1 if side > 0 else -1)
            old = self.seen.get(int(tid))
            last_count = old[3] if old else -1e9
            if old and old[1] != 0 and side != 0 and old[1] != side and now - last_count >= self.min_gap:
                # did the step from the old point to the new one pass through the segment a-b?
                r = (p[0] - old[0][0], p[1] - old[0][1])
                den = r[0] * dy - r[1] * dx
                if abs(den) > 1e-9:
                    t = ((a[0] - old[0][0]) * dy - (a[1] - old[0][1]) * dx) / den
                    u = ((a[0] - old[0][0]) * r[1] - (a[1] - old[0][1]) * r[0]) / den
                    if 0 <= t <= 1 and 0 <= u <= 1:
                        going_in = (old[1] < 0 < side) != bool(self.line.get("swap"))
                        self.n_in += going_in
                        self.n_out += not going_in
                        last_count = now
            self.seen[int(tid)] = ((p[0], p[1]), side if side else (old[1] if old else 0), now, last_count)
        for tid in [t for t, v in self.seen.items() if now - v[2] > 2.0]:
            del self.seen[tid]


# ====================================================================== zone runtime
class ZoneRT:
    def __init__(self, z, cfg):
        self.z, self.cfg = z, cfg
        self.counts, self.count, self.boxes = deque(maxlen=COUNT_SMOOTH), 0, np.zeros((0, 4))
        self.poly = None
        self.latch_over = Latch(FULL, cfg["level_margin"])
        self.deb_over = Debounce(cfg["zone_dwell_seconds"], 2.0)
        self.deb_stop = Debounce(cfg["lm_dwell_s"])
        self.deb_slow = Debounce(cfg["lm_dwell_s"])
        self.deb_multi = Debounce(cfg["lm_dwell_s"])
        self.m = None                         # last local-motion numbers

    @property
    def util(self):
        return self.count / max(1, self.z["capacity"])


class StreamAnalyzer:
    def __init__(self, forest, M, thr, capacity, cfg, zones=(), lines=(), live=True, camera="",
                 umn=False, tracking=False):
        self.forest, self.M, self.thr, self.capacity = forest, M, float(thr), max(1, int(capacity))
        self.cfg, self.live, self.camera, self.umn, self.tracking = cfg, live, camera, umn, tracking
        self.health = CameraHealth(cfg, live)
        self.flows, self.recent = deque(maxlen=pc.T), deque(maxlen=M)
        self.prev, self.new_flows, self.last_sample, self.last_score = None, 0, None, 0.0
        self.high, self.last_trigger = False, -1e9
        m = cfg["level_margin"]
        self.l_full, self.l_crowd, self.l_watch = Latch(FULL, m), Latch(CROWDED, m), Latch(WATCH_AT, m)
        self.t_risk = Trend(cfg["trend_window_s"], cfg["trend_risk_delta"])
        self.t_occ = Trend(cfg["trend_window_s"], cfg["trend_occ_delta"])
        self._trend_t, self.trend_cache = -9.0, None
        self.size, self.last_det_seq = None, None
        self.unavailable, self.active, self._upd_t = False, {}, -9.0
        self.set_zones(zones, lines)

    # ------------------------------------------------------------------ setup
    def set_zones(self, zones, lines):
        self.zrt = [ZoneRT(z, self.cfg) for z in zones]
        self.lines = [LineCounter(l, self.cfg["track_line_gap_s"]) for l in lines]
        self.size = None

    def reset_motion(self):
        """Start measuring afresh (camera cut, stalled stream, feed came back)."""
        self.prev, self.new_flows = None, 0
        self.flows.clear()
        self.recent.clear()

    # ------------------------------------------------------------------ events
    def _event(self, kind, typ, zone, level, title, reason, rule, actions, score, occ, people):
        zname = next((r.z["name"] for r in self.zrt if r.z["id"] == zone), None)
        return dict(kind=kind, type=typ, zone=zone, zone_name=zname, level=level, title=title, reason=reason, rule=rule,
                    actions=list(actions), score=float(score), occupancy=float(occ), people=int(people),
                    threshold=self.thr)

    def _toggle(self, key, on, events, make):
        """Emit a start/clear event when an incident switches on or off."""
        if on and key not in self.active:
            self.active[key] = True
            events.append(make("start"))
        elif not on and key in self.active:
            del self.active[key]
            events.append(make("clear"))

    # ------------------------------------------------------------------ detections -> zones, lines
    def _new_detection(self, boxes, ids, now, w, h):
        feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]) if len(boxes) else np.zeros((0, 2))
        for rt in self.zrt:
            inside = [i for i, p in enumerate(feet) if point_in_poly(p, rt.poly)]
            rt.boxes = boxes[inside] if inside else np.zeros((0, 4))
            rt.counts.append(len(inside))
            rt.count = int(round(float(np.median(rt.counts))))
        if ids is not None and len(ids) == len(feet):
            for lc in self.lines:
                lc.update(ids, feet, now, w, h)

    # ------------------------------------------------------------------ local motion (heuristic)
    def _local_motion(self, rt, w, h):
        c = self.cfg
        if len(rt.boxes) == 0 or not self.flows:
            rt.m = None
            return
        pm = np.zeros((pc.R, pc.R), np.uint8)
        for x1, y1, x2, y2 in rt.boxes:
            cv2.rectangle(pm, (max(0, int(x1 * pc.R / w)), max(0, int(y1 * pc.R / h))),
                          (min(pc.R - 1, int(x2 * pc.R / w)), min(pc.R - 1, int(y2 * pc.R / h))), 1, -1)
        pm = pm.astype(bool)
        if pm.sum() < 40:
            rt.m = None
            return
        K = min(len(self.flows), int(c["lm_window_flows"]))
        sel = np.asarray(list(self.flows)[-K:])[:, pm]                  # (K, pixels, 3)
        mag = sel[..., 2]
        hist, _ = np.histogram(np.arctan2(sel[..., 1], sel[..., 0]), bins=8, range=(-np.pi, np.pi), weights=mag)
        p = hist / (hist.sum() + 1e-8)
        ent = float(-(p * np.log(p + 1e-8)).sum() / math.log(8)) if hist.sum() > 1e-3 else 0.0
        rt.m = dict(speed=float(mag.mean()), spread=ent, still=float((mag < 0.03).mean()),
                    fast=float((mag > 0.3).mean()))

    def _flags(self, rt, now):
        c, m = self.cfg, rt.m
        ok = m is not None and rt.count >= c["lm_min_people"]
        crowded = rt.util >= c["lm_congest_util"]
        stop = ok and crowded and m["speed"] < c["lm_stop_speed"]
        slow = ok and crowded and not stop and m["speed"] < c["lm_slow_speed"]
        multi = ok and m["spread"] >= c["lm_multi_entropy"] and m["speed"] >= c["lm_multi_speed"]
        return (rt.deb_stop.update(stop, now), rt.deb_slow.update(slow, now), rt.deb_multi.update(multi, now))

    def _reasons(self, rt, f_stop, f_slow, f_multi):
        c, m, out = self.cfg, rt.m, []
        if m is None:
            return out
        if f_stop:
            out.append(f"Stopped: average motion {m['speed']:.2f} is below {c['lm_stop_speed']:.2f} with "
                       f"{rt.count} people ({rt.util * 100:.0f}% of capacity used).")
        if f_slow:
            out.append(f"Slow: average motion {m['speed']:.2f} is below {c['lm_slow_speed']:.2f} with "
                       f"{rt.count} people ({rt.util * 100:.0f}% of capacity used).")
        if f_multi:
            out.append(f"Multidirectional: direction spread {m['spread']:.2f} is at least "
                       f"{c['lm_multi_entropy']:.2f} while motion is {m['speed']:.2f} (at least {c['lm_multi_speed']:.2f}).")
        return out

    # ------------------------------------------------------------------ main step
    def step(self, frame, now, boxes, count, ids=None, det_seq=0, connected=True, new_frame=True):
        h, w = frame.shape[:2]
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if (w, h) != self.size:
            self.size = (w, h)
            for rt in self.zrt:
                rt.poly = poly_px(rt.z["polygon"], w, h)
        if new_frame:
            self.health.note_frame(frame, now)
        hs = self.health.state(now, connected)
        events = []
        if not hs["usable"]:
            if not self.unavailable:
                self.unavailable = True
                self.reset_motion()
                self.high = False
                for key in list(self.active):                  # nothing can be judged any more
                    self._toggle(key, False, events, lambda k, key=key: dict(
                        kind=k, type=key[0], zone=key[1], score=0.0, occupancy=0.0))
            return self._snapshot(hs, events, count, None)
        if self.unavailable:
            self.unavailable = False
            self.reset_motion()

        # ---- panic motion: 10 samples per second (same method as before) ----
        if new_frame and (self.last_sample is None or now - self.last_sample >= SAMPLE_EVERY - 0.005):
            if self.last_sample is not None and now - self.last_sample > 1.0:
                self.reset_motion()                            # the stream stalled
            self.last_sample = now
            g = pc.prep(frame, self.umn)
            if self.prev is not None:
                self.flows.append(pc.flow(self.prev, g))
                self.new_flows += 1
                if len(self.flows) == pc.T and self.new_flows % pc.STRIDE == 0:
                    self.last_score = float(self.forest.predict_proba(
                        pc.clip_features(list(self.flows))[None])[0, 1])
                    self.recent.append(self.last_score)
            self.prev = g
            for rt in self.zrt:
                self._local_motion(rt, w, h)

        if det_seq != self.last_det_seq:
            self.last_det_seq = det_seq
            self._new_detection(boxes, ids, now, w, h)

        risk = float(np.mean(self.recent)) if self.recent else 0.0
        frame_density = count / self.capacity
        density = max((rt.util for rt in self.zrt), default=frame_density)

        # ---- HIGH: enter on M scores in a row >= threshold (unchanged), leave with a lower limit ----
        c = self.cfg
        trigger = len(self.recent) == self.M and min(self.recent) >= self.thr
        clear_thr = max(0.0, self.thr - c["clear_margin"])
        if not self.high and trigger:
            self.high, self.last_trigger = True, now
        elif self.high:
            if trigger:
                self.last_trigger = now
            elif now - self.last_trigger >= c["hold_seconds"] and risk < clear_thr:
                self.high = False

        # ---- level (same fixed rules) with a release margin on the two MEDIUM conditions ----
        dens_eff = density
        if self.l_full.update(density):
            dens_eff = max(dens_eff, FULL)
        if self.l_crowd.update(density):
            dens_eff = max(dens_eff, CROWDED)
        risk_eff = max(risk, WATCH_AT) if self.l_watch.update(risk) else risk
        level, title, actions = decide(self.high, risk_eff, dens_eff)
        worst = max(self.zrt, key=lambda r: r.util, default=None)
        if self.zrt and title == "OVERCROWDED" and worst is not None:
            title = f"ZONE OVER CAPACITY: {worst.z['name']}"

        # ---- zone numbers, flags, events ----
        zsnap = []
        for rt in self.zrt:
            f_stop, f_slow, f_multi = self._flags(rt, now)
            over = rt.deb_over.update(rt.latch_over.update(rt.util), now)
            zname, u = rt.z["name"], rt.util
            self._toggle(("OVER_CAPACITY", rt.z["id"]), over, events, lambda k, rt=rt, zname=zname, u=u: self._event(
                k, "OVER_CAPACITY", rt.z["id"], "MEDIUM", f"ZONE OVER CAPACITY: {zname}",
                f"Zone '{zname}' has {rt.count} people for a capacity of {rt.z['capacity']} "
                f"({u * 100:.0f}% capacity used) for at least {c['zone_dwell_seconds']:.0f} s.",
                f"Rule: capacity used >= 100% for {c['zone_dwell_seconds']:.0f} s",
                decide(False, 0.0, FULL)[2], risk, u, rt.count))
            cong = f_stop or f_slow
            reasons = self._reasons(rt, f_stop, f_slow, f_multi)
            self._toggle(("CONGESTION", rt.z["id"]), cong, events, lambda k, rt=rt, zname=zname, reasons=reasons, u=u: self._event(
                k, "CONGESTION", rt.z["id"], "MEDIUM", f"SLOW OR STOPPED MOVEMENT: {zname}",
                " ".join(reasons) or "Slow or stopped movement.",
                "Heuristic rule (not validated): low local motion with enough people and capacity used",
                ["Check this zone for a blockage", "Open an alternative route", "Send staff to help people move"],
                risk, u, rt.count))
            zsnap.append(dict(
                id=rt.z["id"], name=zname, kind=rt.z["kind"], capacity=rt.z["capacity"], count=rt.count,
                util=round(u, 3), poly=rt.z["polygon"],
                state="OVER_CAPACITY" if rt.latch_over.on else ("NEAR_CAPACITY" if u >= CROWDED else "OK"),
                flags=[n for n, f in (("STOPPED", f_stop), ("SLOW", f_slow), ("MULTIDIRECTIONAL", f_multi)) if f],
                reasons=reasons,
                motion=None if rt.m is None else {k: round(v, 3) for k, v in rt.m.items()}))

        if self.high:
            near = [r for r in self.zrt if r.m]
            hint = (f" Fastest local motion: zone '{max(near, key=lambda r: r.m['speed']).z['name']}' "
                    "(heuristic hint only; the panic score covers the whole picture).") if near else ""
            last = ", ".join(f"{s:.2f}" for s in list(self.recent))
            self._toggle(("PANIC", None), True, events, lambda k: self._event(
                k, "PANIC", None, "HIGH", title,
                f"{self.M} panic scores in a row at or above {self.thr:.2f} (last: {last}); "
                f"{count} people, {density * 100:.0f}% capacity used." + hint,
                f"Rule: {self.M} RandomForest scores in a row >= {self.thr:.2f} (whole picture)",
                actions, risk, density, count))
        else:
            self._toggle(("PANIC", None), False, events, lambda k: dict(
                kind=k, type="PANIC", zone=None, score=risk, occupancy=density))
        if now - self._upd_t >= 2.0:
            self._upd_t = now
            for typ, zone in self.active:
                u_ = next((r.util for r in self.zrt if r.z["id"] == zone), density)
                events.append(dict(kind="update", type=typ, zone=zone, score=risk, occupancy=u_))

        # ---- trends and early warning (a rising trend, not a prediction) ----
        if now - self._trend_t >= 0.5:
            self._trend_t = now
            self.t_risk.add(now, risk)
            self.t_occ.add(now, density)
            self.trend_cache = (self.t_risk.label(), self.t_occ.label())
        early = []
        if self.trend_cache and not self.high:
            (rl, rch, _, _), (ol, och, _, _) = self.trend_cache
            if rl == "rising" and c["early_risk"] <= risk < self.thr:
                early.append(f"Panic score is rising (+{rch:.2f} over {c['trend_window_s']:.0f} s, now {risk:.2f}).")
            if ol == "rising" and c["early_occ"] <= density < FULL:
                early.append(f"Capacity used is rising (+{och * 100:.0f} points over {c['trend_window_s']:.0f} s, "
                             f"now {density * 100:.0f}%).")
        return self._snapshot(hs, events, count, dict(
            level=level, title=title, actions=actions, risk=risk, density=density, frame_density=frame_density,
            zones=zsnap, early=early))

    # ------------------------------------------------------------------ result
    def _snapshot(self, hs, events, count, r):
        tr = self.trend_cache
        base = dict(health=hs, events=events, camera=self.camera, threshold=self.thr, capacity=self.capacity,
                    tracking=dict(requested=self.tracking, active=False, note=""),
                    lines=[dict(id=l.line["id"], name=l.line["name"], a=l.line["a"], b=l.line["b"],
                                swap=bool(l.line.get("swap")), n_in=l.n_in, n_out=l.n_out, net=l.n_in - l.n_out)
                           for l in self.lines],
                    trend=dict(risk=tr[0][0] if tr else "collecting", risk_change=round(tr[0][1], 3) if tr else 0,
                               occupancy=tr[1][0] if tr else "collecting",
                               occupancy_change=round(tr[1][1], 3) if tr else 0),
                    last_score=self.last_score)
        if r is None:                                           # feed unusable: risk UNKNOWN, never LOW
            base.update(level="UNKNOWN", title="RISK UNAVAILABLE", actions=list(UNKNOWN_ACTIONS), risk=None,
                        density=None, frame_density=None, people=None, zones=[], early=[], risk_available=False,
                        alert=False)
            base["early_warning"] = dict(active=False, reasons=[])
            return base
        base.update(r, people=int(count), risk_available=True, alert=self.high)
        base["early_warning"] = dict(active=bool(r["early"]), reasons=r["early"])
        return base


# ====================================================================== shared set-up and drawing
def make_analyzer(forest, M, thr, capacity, source, live, umn=False, use_zones=True, track=None,
                  zone_store=None):
    """Builds a StreamAnalyzer with the saved settings and the zones saved for this camera.
    -> (analyzer, settings, camera_key, [warnings])"""
    import settings
    import zones as zmod
    cfg, warns = settings.load()
    key = zmod.camera_key(source)
    zc = dict(zones=[], lines=[], errors=[])
    if use_zones:
        store = zone_store or zmod.ZoneStore()
        zc = store.get(key)
        warns = warns + zc["errors"] + ([store.warning] if store.warning else [])
    tracking = cfg["track_enabled"] if track is None else bool(track)
    an = StreamAnalyzer(forest, M, thr, capacity, cfg, zones=zc["zones"], lines=zc["lines"], live=live,
                        camera=key, umn=umn, tracking=tracking)
    return an, cfg, key, warns


_ZCOL = {"OK": (0, 170, 0), "NEAR_CAPACITY": (0, 165, 255), "OVER_CAPACITY": (0, 0, 230)}   # BGR
_HCOL = {"LOW_QUALITY": (0, 165, 255), "STALE": (0, 0, 230), "DISCONNECTED": (0, 0, 230)}


def _label(img, text, org, col, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, img.shape[1] - tw - 8))
    y = max(th + 6, min(y, img.shape[0] - 6))
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 4, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def draw_overlay(disp, snap):
    """Zone outlines with counts, entry/exit lines, camera-health badge and early warning, drawn on the picture."""
    oh, ow = disp.shape[:2]
    for z in snap.get("zones", []):
        pts = np.array([[p[0] * ow, p[1] * oh] for p in z["poly"]], np.int32)
        col = _ZCOL.get(z["state"], (200, 200, 200))
        layer = disp.copy()
        cv2.fillPoly(layer, [pts], col)
        cv2.addWeighted(layer, 0.15, disp, 0.85, 0, dst=disp)
        cv2.polylines(disp, [pts], True, col, 2, cv2.LINE_AA)
        txt = f"{z['name']} {z['count']}/{z['capacity']} ({z['util'] * 100:.0f}% used)"
        if z["flags"]:
            txt += "  " + "/".join(z["flags"])
        _label(disp, txt, (pts[:, 0].min() + 4, pts[:, 1].min() + 18), col)
    for ln in snap.get("lines", []):
        a = (int(ln["a"][0] * ow), int(ln["a"][1] * oh))
        b = (int(ln["b"][0] * ow), int(ln["b"][1] * oh))
        cv2.line(disp, a, b, (0, 255, 255), 2, cv2.LINE_AA)
        mx, my, dx, dy = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2, b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy) or 1.0
        sgn = -1 if ln.get("swap") else 1
        # arrow points to the side counted as "in" (the normal (-dy, dx) of a->b, reversed when swap is set)
        ax, ay = -dy / n * 25 * sgn, dx / n * 25 * sgn
        cv2.arrowedLine(disp, (mx, my), (int(mx + ax), int(my + ay)), (0, 255, 255), 2, tipLength=0.4)
        _label(disp, f"{ln['name']}: in {ln['n_in']} out {ln['n_out']} (estimate)", (mx + 6, my), (0, 255, 255))
    h = snap.get("health", {})
    if h.get("state") not in (None, "CONNECTED"):
        _label(disp, f"CAMERA: {h['state'].replace('_', ' ')}", (ow - 230, 54), _HCOL.get(h["state"], (255, 255, 255)), 0.6)
    ew = snap.get("early_warning", {})
    if ew.get("active"):
        _label(disp, "EARLY WARNING (rising trend): " + ew["reasons"][0], (8, oh - 10), (0, 200, 255), 0.5)
