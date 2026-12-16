"""
Automated checks for the new analytics. No camera, no YOLO and no dataset needed.
Run from the project folder:   python -m unittest discover -s tests -v
(The first test needs panic_detector.joblib; it is skipped if that file is missing.)
"""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import settings                                   # noqa: E402
from analytics import StreamAnalyzer, LineCounter, Trend, Debounce   # noqa: E402

W, H = 320, 240
CFG, _ = settings.load()
CFG = dict(CFG)


class ScriptedForest:
    """Pretends to be the RandomForest and returns the scores we give it, one per call."""

    def __init__(self, scores):
        self.scores, self.i = list(scores), 0

    def predict_proba(self, X):
        s = self.scores[min(self.i, len(self.scores) - 1)]
        self.i += 1
        return np.array([[1 - s, s]])


_GRAD = np.tile(np.linspace(60, 200, W, dtype=np.float32), (H, 1))[..., None].repeat(3, axis=2)


def gray_frame(level=120, noise=2.0, seed=0):
    """a textured background (a real scene is never flat)"""
    rng = np.random.default_rng(seed)
    return np.clip(_GRAD + rng.normal(0, noise, (H, W, 3)), 0, 255).astype(np.uint8)


def people(n, speed, t, x0=40, y0=60, cols=6):
    """n people drawn as rectangles; returns (frame, boxes). speed in px per frame at 30 fps."""
    f = gray_frame(seed=int(t * 30) % 5)
    boxes = []
    for k in range(n):
        x = x0 + (k % cols) * 30 + (speed * t * 30) % 40
        y = y0 + (k // cols) * 40
        cv2.rectangle(f, (int(x - 6), int(y - 14)), (int(x + 6), int(y + 14)), (30, 40, 200), -1)
        for yy in range(int(y - 14), int(y + 14), 4):          # stripes: optical flow needs texture
            cv2.line(f, (int(x - 6), yy), (int(x + 6), yy), (250, 250, 250), 1)
        boxes.append([x - 6, y - 14, x + 6, y + 14])
    return f, np.array(boxes, float)


def run(an, seconds, make, fps=30, det_every=10, t0=0.0):
    snaps = []
    for i in range(int(seconds * fps)):
        t = t0 + i / fps
        f, b = make(t)
        snaps.append(an.step(f, t, b, len(b), det_seq=int(t * fps) // det_every))
    return snaps


ZONE_LEFT = dict(id="z1", name="Left gate", kind="entrance", capacity=10,
                 polygon=[[0, 0], [0.6, 0], [0.6, 1], [0, 1]])
LINE = dict(id="l1", name="Door", a=[0.5, 0.0], b=[0.5, 1.0], swap=False)


class Regression(unittest.TestCase):
    """The panic score must be exactly what the original loop in crowd_system.py produced."""

    @unittest.skipUnless((HERE / "panic_detector.joblib").exists(), "panic_detector.joblib not found")
    def test_scores_match_original_loop(self):
        import joblib
        from collections import deque
        import panic_core as pc
        det = joblib.load(HERE / "panic_detector.joblib")
        forest, M = det["model"], det["min_run"]
        an = StreamAnalyzer(forest, M, det["threshold"], 20, CFG, live=False, camera="c")
        flows, recent, prev, nf = deque(maxlen=pc.T), deque(maxlen=M), None, 0
        worst = 0.0
        for i in range(30 * 12):
            t = i / 30
            f, b = people(10, 1.0 + (3.0 if 5 < t < 8 else 0.0), t)
            if i % 3 == 0:                                   # the original sampled every 3rd frame
                g = pc.prep(f)
                if prev is not None:
                    flows.append(pc.flow(prev, g))
                    nf += 1
                    if len(flows) == pc.T and nf % pc.STRIDE == 0:
                        recent.append(float(forest.predict_proba(pc.clip_features(list(flows))[None])[0, 1]))
                prev = g
            old_risk = float(np.mean(recent)) if recent else 0.0
            snap = an.step(f, t, b, len(b), det_seq=i // 10)
            worst = max(worst, abs(old_risk - snap["risk"]))
        self.assertEqual(worst, 0.0)


class EvaluationClips(unittest.TestCase):
    @unittest.skipUnless((HERE / "umn_clips.npz").exists() and (HERE / "umn_frame_labels.npy").exists(),
                         "UMN label and clip files not found")
    def test_clip_plan_matches_saved_clips(self):
        import evaluate
        plan, runs = evaluate.build_plan(np.load(HERE / "umn_frame_labels.npy").astype(bool), [1453, 5596])
        d = np.load(HERE / "umn_clips.npz")
        self.assertEqual(len(plan), len(d["y"]))
        self.assertTrue((np.array([p["y"] for p in plan]) == d["y"]).all())
        self.assertTrue((np.array([p["episode"] for p in plan]) == d["episode"]).all())
        self.assertTrue((np.array([p["scene"] for p in plan]) == d["scene"]).all())

    def test_metrics_helpers(self):
        import evaluate
        self.assertEqual(evaluate.alert_starts([0.1, 0.6, 0.6, 0.6, 0.1, 0.6, 0.6], 0.55, 3), [3])
        lo, hi = evaluate.wilson(10, 11)
        self.assertTrue(0.6 < lo < 0.9 < hi <= 1.0)
        lo, hi = evaluate.poisson_ci(0, 3.0)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 1.0)                           # 0 false alerts in 3 min does not prove a rate of 0


class HighLogic(unittest.TestCase):
    def analyzer(self, scores, thr=0.55):
        return StreamAnalyzer(ScriptedForest(scores), 3, thr, 20, CFG, live=False, camera="file:t")

    def test_enter_needs_three_in_a_row(self):
        an = self.analyzer([0.1] * 3 + [0.7, 0.7, 0.2, 0.7, 0.7, 0.2] + [0.1] * 40)
        highs = [s["alert"] for s in run(an, 8, lambda t: people(6, 0.1, t))]
        self.assertFalse(any(highs), "two high scores, a dip, two more must NOT enter HIGH")

    def test_enter_and_hysteresis(self):
        # 3 high scores enter HIGH; scores hovering between clear (0.45) and threshold (0.55) keep it on
        an = self.analyzer([0.1] * 3 + [0.7] * 4 + [0.5] * 25 + [0.05] * 40)
        snaps = run(an, 15, lambda t: people(6, 0.1, t))
        starts = [e for s in snaps for e in s["events"] if e["kind"] == "start" and e["type"] == "PANIC"]
        clears = [e for s in snaps for e in s["events"] if e["kind"] == "clear" and e["type"] == "PANIC"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(clears), 1)
        mid = [s["alert"] for s in snaps[int(5 * 30):int(9 * 30)]]
        self.assertTrue(all(mid), "HIGH must hold while the smoothed score stays above the clear limit")
        self.assertFalse(snaps[-1]["alert"])
        self.assertIn("Rule: 3 RandomForest scores", starts[0]["rule"])


class Zones(unittest.TestCase):
    def test_counts_capacity_and_over_capacity_event(self):
        cfg = dict(CFG, zone_dwell_seconds=2.0)
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 500, cfg, zones=[ZONE_LEFT], live=False, camera="c")
        snaps = run(an, 8, lambda t: people(12, 0.0, t, x0=20, cols=6))   # 12 people, all in the left zone
        z = snaps[-1]["zones"][0]
        self.assertEqual(z["count"], 12)
        self.assertAlmostEqual(z["util"], 1.2, places=2)
        self.assertEqual(z["state"], "OVER_CAPACITY")
        starts = [e for s in snaps for e in s["events"] if e["kind"] == "start" and e["type"] == "OVER_CAPACITY"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["zone_name"], "Left gate")
        self.assertEqual(snaps[-1]["level"], "MEDIUM")
        self.assertIn("ZONE OVER CAPACITY", snaps[-1]["title"])

    def test_foot_point_decides_zone(self):
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 50, CFG, zones=[ZONE_LEFT], live=False, camera="c")
        f = gray_frame()
        inside = [100, 50, 112, 80]            # foot (106, 80)  -> inside (x < 192)
        outside = [250, 50, 262, 80]
        s = an.step(f, 0.0, np.array([inside, outside], float), 2, det_seq=1)
        self.assertEqual(s["zones"][0]["count"], 1)

    def test_no_zones_keeps_old_behaviour(self):
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 5, CFG, live=False, camera="c")
        s = run(an, 3, lambda t: people(6, 0.0, t))[-1]
        self.assertEqual(s["zones"], [])
        self.assertEqual(s["level"], "MEDIUM")             # 6 people / capacity 5 = overcrowded
        self.assertEqual(s["title"], "OVERCROWDED")
        self.assertAlmostEqual(s["density"], 1.2)

    def test_over_capacity_does_not_flicker(self):
        cfg = dict(CFG, zone_dwell_seconds=0.0)
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 500, cfg, zones=[ZONE_LEFT], live=False, camera="c")
        counts = [11, 10, 11, 10, 11, 10, 11, 10, 11, 10]   # 100%/110% bouncing
        levels = []
        for k, n in enumerate(counts):
            f, b = people(n, 0, 0, x0=20, cols=6)
            for j in range(6):
                levels.append(an.step(f, k * 0.5 + j * 0.1, b, n, det_seq=k * 10 + j)["level"])
        self.assertEqual(set(levels[10:]), {"MEDIUM"})


class LocalMotion(unittest.TestCase):
    def test_stopped_vs_moving(self):
        cfg = dict(CFG, lm_dwell_s=1.0)
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 500, cfg, zones=[ZONE_LEFT], live=False, camera="c")
        still = run(an, 6, lambda t: people(8, 0.0, t, x0=20))[-1]["zones"][0]
        self.assertTrue({"STOPPED", "SLOW"} & set(still["flags"]), still)
        self.assertTrue(any("below" in r for r in still["reasons"]))
        an2 = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 500, cfg, zones=[ZONE_LEFT], live=False, camera="c")
        fast = run(an2, 6, lambda t: people(8, 1.5, t, x0=20))[-1]["zones"][0]
        self.assertFalse({"STOPPED", "SLOW"} & set(fast["flags"]), fast)
        self.assertGreater(fast["motion"]["speed"], still["motion"]["speed"])

    def test_not_judged_with_too_few_people(self):
        cfg = dict(CFG, lm_dwell_s=0.5)
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 500, cfg, zones=[ZONE_LEFT], live=False, camera="c")
        z = run(an, 5, lambda t: people(2, 0.0, t, x0=20))[-1]["zones"][0]
        self.assertEqual(z["flags"], [])

    def test_local_motion_not_part_of_panic_score(self):
        an = StreamAnalyzer(ScriptedForest([0.2]), 3, 0.55, 500, CFG, zones=[ZONE_LEFT], live=False, camera="c")
        s = run(an, 4, lambda t: people(8, 0.0, t, x0=20))[-1]
        self.assertAlmostEqual(s["risk"], 0.2, places=2)   # panic score = forest output only


class Trends(unittest.TestCase):
    def test_trend_labels(self):
        t = Trend(20, 0.1)
        for k in range(40):
            t.add(k * 0.5, 0.2 + 0.02 * k)
        self.assertEqual(t.label()[0], "rising")
        t = Trend(20, 0.1)
        for k in range(40):
            t.add(k * 0.5, 0.5)
        self.assertEqual(t.label()[0], "steady")
        t = Trend(20, 0.1)
        for k in range(40):
            t.add(k * 0.5, 0.9 - 0.02 * k)
        self.assertEqual(t.label()[0], "falling")
        self.assertEqual(Trend(20, 0.1).label()[0], "collecting")

    def test_early_warning_on_rising_occupancy(self):
        cfg = dict(CFG, trend_window_s=10.0)
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 20, cfg, live=False, camera="c")
        snaps = []
        for i in range(30 * 20):
            t = i / 30
            n = 8 + int(t * 0.5)                       # 8 -> 18 people, still under capacity 20
            f, b = people(n, 0.0, 0)
            snaps.append(an.step(f, t, b, n, det_seq=i // 10))
        last = snaps[-1]
        self.assertEqual(last["trend"]["occupancy"], "rising")
        self.assertTrue(last["early_warning"]["active"])
        self.assertEqual(last["level"], "LOW")           # early warning does not change the level
        self.assertIn("Capacity used is rising", last["early_warning"]["reasons"][0])


class Health(unittest.TestCase):
    def live(self):
        return StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 20, CFG, live=True, camera="cam:0")

    def test_no_frames_is_unknown_not_low(self):
        an = self.live()
        for i in range(30):
            f, b = people(5, 0.05, i / 10)
            an.step(f, i / 10, b, 5, det_seq=i)
        f, b = people(5, 0, 0)
        s = an.step(f, 3.0 + CFG["hl_no_frame_s"] + 1, b, 5, new_frame=False)
        self.assertEqual(s["health"]["state"], "STALE")
        self.assertEqual(s["level"], "UNKNOWN")
        self.assertFalse(s["risk_available"])
        self.assertIsNone(s["risk"])

    def test_disconnected(self):
        an = self.live()
        f, b = people(5, 0, 0)
        s = an.step(f, 0.0, b, 5, connected=False, new_frame=False)
        self.assertEqual(s["health"]["state"], "DISCONNECTED")
        self.assertEqual(s["level"], "UNKNOWN")

    def test_frozen_picture(self):
        cfg = dict(CFG, hl_frozen_s=3.0)
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 20, cfg, live=True, camera="cam:0")
        f = gray_frame()
        last = None
        for i in range(200):
            last = an.step(f.copy(), i * 0.1, np.zeros((0, 4)), 0, det_seq=i)
        self.assertEqual(last["health"]["state"], "STALE")
        self.assertIn("frozen", last["health"]["detail"])

    def test_dark_picture_is_unusable_and_recovers(self):
        an = self.live()
        dark = np.zeros((H, W, 3), np.uint8)
        for i in range(60):
            s = an.step(dark, i * 0.1, np.zeros((0, 4)), 0, det_seq=i)
        self.assertEqual(s["health"]["state"], "LOW_QUALITY")
        self.assertEqual(s["level"], "UNKNOWN")
        for i in range(60, 110):
            f, b = people(5, 0.05, i / 10)
            s = an.step(f, i * 0.1, b, 5, det_seq=i)
        self.assertEqual(s["health"]["state"], "CONNECTED")
        self.assertEqual(s["level"], "LOW")

    def test_video_file_never_flagged_stale(self):
        an = StreamAnalyzer(ScriptedForest([0.1]), 3, 0.55, 20, CFG, live=False, camera="file:x")
        f = gray_frame()
        for i in range(400):
            s = an.step(f.copy(), i * 0.1, np.zeros((0, 4)), 0, det_seq=i)
        self.assertEqual(s["health"]["state"], "CONNECTED")


class Lines(unittest.TestCase):
    def test_in_out_and_jitter(self):
        lc = LineCounter(dict(a=[0.5, 0.0], b=[0.5, 1.0], swap=False), min_gap=3.0)
        w, h = 320, 240
        # id 1 walks left -> right across x=160; id 2 right -> left; id 3 jitters near the line
        for k, x in enumerate([100, 140, 180, 220]):
            lc.update([1], [(x, 100)], k * 0.5, w, h)
        for k, x in enumerate([220, 180, 140, 100]):
            lc.update([2], [(x, 100)], k * 0.5, w, h)
        for k, x in enumerate([150, 170, 150, 170, 150]):
            lc.update([3], [(x, 100)], k * 0.2, w, h)
        self.assertEqual(lc.n_in + lc.n_out, 3)           # 1 in, 1 out, jitter counted once only
        self.assertEqual((lc.n_in, lc.n_out) in [(2, 1), (1, 2)], True)

    def test_crossing_outside_segment_not_counted(self):
        lc = LineCounter(dict(a=[0.5, 0.4], b=[0.5, 0.6], swap=False), min_gap=0)
        for k, x in enumerate([100, 220]):
            lc.update([1], [(x, 20)], k, 320, 240)         # crosses the infinite line, but above the segment
        self.assertEqual(lc.n_in + lc.n_out, 0)

    def test_in_direction_matches_the_arrow(self):
        """The arrow is drawn along the normal (-dy, dx) of a->b. Crossing toward it must count as IN."""
        a, b = (0.5, 0.0), (0.5, 1.0)                      # a vertical line, drawn top to bottom
        dx, dy = (b[0] - a[0]) * 320, (b[1] - a[1]) * 240
        nx, ny = -dy, dx                                   # arrow direction in pixels: (-240, 0) = to the left
        lc = LineCounter(dict(a=list(a), b=list(b), swap=False), 0)
        start = (160 - nx / abs(nx) * 40, 100)             # begin on the far side, walk along the arrow
        for k in range(3):
            lc.update([1], [(start[0] + nx / abs(nx) * 40 * k, 100)], k, 320, 240)
        self.assertEqual((lc.n_in, lc.n_out), (1, 0))

    def test_swap_flips_direction(self):
        a = LineCounter(dict(a=[0.5, 0.0], b=[0.5, 1.0], swap=False), 0)
        b = LineCounter(dict(a=[0.5, 0.0], b=[0.5, 1.0], swap=True), 0)
        for lc in (a, b):
            for k, x in enumerate([100, 220]):
                lc.update([1], [(x, 100)], k, 320, 240)
        self.assertEqual((a.n_in, a.n_out), (b.n_out, b.n_in))


class Debouncing(unittest.TestCase):
    def test_debounce(self):
        d = Debounce(2.0, 1.0)
        self.assertFalse(d.update(True, 0.0))
        self.assertFalse(d.update(True, 1.5))
        self.assertTrue(d.update(True, 2.1))
        self.assertTrue(d.update(False, 2.5))
        self.assertFalse(d.update(False, 3.6))


if __name__ == "__main__":
    unittest.main()
