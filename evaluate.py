"""
evaluate.py - offline evaluation of the panic detector (RandomForest + alert rule)

What it reports (per protocol, and per camera):
  * event recall            panic events caught / total (with a 95% interval)
  * false alerts per minute of calm footage (with a 95% interval, and the raw counts)
  * detection delay         seconds between the LABELLED start of a panic and the alert
                            (negative = the alert came before the labelled start)
  * AUC                     how well the raw scores separate panic clips from calm ones
  * processing FPS          how fast the motion pipeline runs on this PC (full mode only)

Two protocols, both with the alert rule (threshold and clips-in-a-row) tuned ONLY on training footage:
  A) NEW EVENTS, KNOWN CAMERAS   whole panic events are held out (like build_detector.py)
  B) NEW CAMERA                  a whole camera is held out (train on the other cameras, test on it)
Nested tuning: inside each training set the rule is chosen from out-of-fold predictions of that
training set only. The held-out footage is never used to pick anything.

Label format used (nothing is invented):
  umn_frame_labels.npy   True/False for every frame (True = labelled abnormal), made by umn_labels.py
  camera cuts            frame numbers where the video switches to another camera (UMN: 1453 5596)
  clips                  same clips as train_umn.py: every 3rd frame, 10 flow frames, new clip every 3 samples

Run (VS Code terminal, venv active):
  python evaluate.py                     full run on Crowd-Activity-All.avi at 128 px (the deployed setup)
  python evaluate.py --quick             uses umn_clips.npz (64 px flows already saved). Fast, but NOT the
                                         deployed 128 px setup, and it cannot measure processing FPS
  python evaluate.py --yolo-bench 100    also time the people counter on 100 frames
Writes evaluation_report.md and evaluation_results.json next to this file.

READ THIS: the data is ONE video with 11 panic events on 3 cameras and only a few minutes of calm
footage. Every number below has a wide interval, and a held-out camera test with 3 cameras trains on
only 2. Results on these cameras do not show that the detector works on a camera it has not seen.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import panic_core as pc

HERE = Path(__file__).resolve().parent
FPS_VIDEO = 30.0                         # UMN is 30 fps; clips use every 3rd frame (10 fps)
STEP = 3                                 # frames between samples
CLIP_SECONDS = pc.STRIDE * STEP / FPS_VIDEO       # a new clip every 0.3 s
TOL_CLIPS = 7                            # an alert within ~2 s (7 clips) of a real panic counts as correct
RUN_OPTIONS = (1, 2, 3)
THRESHOLDS = np.round(np.arange(0.30, 0.951, 0.05), 2)
MAX_FALSE_PER_MIN = 0.5                  # tuning target: at most one false alert every 2 minutes
EP_FOLDS = 6
INNER_FOLDS = 4
SCENE_NAMES = ["lawn", "hall", "plaza"]


# ====================================================================== clips from the labels
def build_plan(labels, cuts):
    """Same clips as train_umn.py / umn_resolution.clip_plan.
    -> list of dict(frames, y, scene, episode); and list of panic runs [(first, last), ...]"""
    n = len(labels)
    runs, start = [], None
    for k in range(n + 1):
        on = k < n and labels[k]
        if on and start is None:
            start = k
        if not on and start is not None:
            runs.append((start, k - 1))
            start = None
    scene_of = lambda f: sum(f >= c for c in cuts)
    scene_start, scene_end = [0] + list(cuts), [c - 1 for c in cuts] + [n - 1]
    plan = []
    for k, (a, b) in enumerate(runs):
        s = scene_of(a)
        same_prev = k > 0 and scene_of(runs[k - 1][0]) == s
        ep_start = runs[k - 1][1] + 1 if same_prev else scene_start[s]
        same_next = k + 1 < len(runs) and scene_of(runs[k + 1][0]) == s
        ep_end = b if same_next else scene_end[s]
        idx = np.arange(ep_start, ep_end + 1, STEP)
        for w in range(0, len(idx) - pc.T, pc.STRIDE):
            fr = idx[w:w + pc.T + 1]
            plan.append(dict(frames=fr, y=int(labels[fr[0]:fr[-1] + 1].mean() >= 0.5), scene=s, episode=k))
    return plan, runs


# ====================================================================== features
def features_from_video(video, plan, mask_caption, cache_path, rebuild):
    """-> F, seconds spent on motion measurement, frames processed"""
    import cv2
    if cache_path.exists() and not rebuild:
        d = np.load(cache_path)
        if len(d["F"]) == len(plan):
            print(f"using saved features {cache_path.name} (use --rebuild to recompute)")
            return d["F"], float(d["secs"]), int(d["frames"])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {video}")
    print("reading video ...", flush=True)
    gray = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        gray.append(pc.prep(f, mask_caption=mask_caption))
    cap.release()
    print(f"measuring motion for {len(plan)} clips ...", flush=True)
    t0, used = time.time(), set()
    F = []
    for p in plan:
        fr = p["frames"]
        used.update(int(i) for i in fr)
        F.append(pc.clip_features([pc.flow(gray[a], gray[b]) for a, b in zip(fr[:-1], fr[1:])]))
    secs = time.time() - t0
    F = np.array(F)
    np.savez_compressed(cache_path, F=F, secs=secs, frames=len(used))
    return F, secs, len(used)


def features_from_cache(path, plan):
    d = np.load(path)
    if len(d["y"]) != len(plan) or not (d["y"] == np.array([p["y"] for p in plan])).all():
        sys.exit(f"{path.name} does not match the labels. Run train_umn.py --rebuild first.")
    return pc.motion_features(d["X"])


# ====================================================================== alert rule and metrics
def alert_starts(scores, thr, m):
    starts, run = [], 0
    for i, s in enumerate(scores):
        run = run + 1 if s >= thr else 0
        if run == m:
            starts.append(i)
    return starts


def score_alerts(p, y, episode, end_t, onset_t, eps, thr, m):
    """-> dict(caught, total, false, delays, events[]) for the episodes in eps"""
    caught, false, delays, events = 0, 0, [], []
    for e in eps:
        idx = np.where(episode == e)[0]
        sc, lab = p[idx], y[idx]
        hit_t = None
        for i in alert_starts(sc, thr, m):
            lo, hi = max(0, i - m + 1 - TOL_CLIPS), i + TOL_CLIPS
            if lab[lo:hi + 1].any():
                hit_t = end_t[idx[i]] if hit_t is None else hit_t
            else:
                false += 1
        if hit_t is not None:
            caught += 1
            delays.append(hit_t - onset_t[e])
        events.append(dict(episode=int(e), caught=hit_t is not None,
                           delay_s=None if hit_t is None else round(float(hit_t - onset_t[e]), 2)))
    return dict(caught=caught, total=len(eps), false=false, delays=delays, events=events)


def tune(oof, y, episode, end_t, onset_t, eps, calm_min):
    """pick (threshold, run) on out-of-fold predictions of the TRAINING footage only"""
    rows = []
    for thr in THRESHOLDS:
        for m in RUN_OPTIONS:
            r = score_alerts(oof, y, episode, end_t, onset_t, eps, thr, m)
            rows.append((float(thr), m, r["caught"], r["false"] / max(calm_min, 1e-9)))
    ok = [r for r in rows if r[3] <= MAX_FALSE_PER_MIN]
    if ok:
        return max(ok, key=lambda r: (r[2], r[1], r[0]))[:2]
    return min(rows, key=lambda r: (r[3], -r[2]))[:2]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def poisson_ci(k, minutes):
    """exact 95% interval for a rate, k events in `minutes` minutes"""
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    hi = chi2.ppf(0.975, 2 * (k + 1)) / 2
    return lo / minutes, hi / minutes


def forest(seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


# ====================================================================== protocols
def run_protocol(title, F, y, scene, episode, end_t, onset_t, outer_folds, group_of, seed, deployed):
    """outer_folds: list of sets of group ids to hold out. -> results dict"""
    p_all = np.full(len(y), np.nan)
    per_fold, pooled = [], dict(caught=0, total=0, false=0, delays=[], events=[], calm_min=0.0)
    per_scene = {}
    for k, held in enumerate(outer_folds, 1):
        te = np.isin(group_of, list(held))
        tr = ~te
        # ---- inner out-of-fold predictions on the training footage (to choose the alert rule) ----
        tr_eps = sorted(set(episode[tr]))
        kf = min(INNER_FOLDS, len(tr_eps))
        oof = np.full(len(y), np.nan)
        for f in range(kf):
            ie = tr & np.isin(episode, [e for j, e in enumerate(tr_eps) if j % kf == f])
            if ie.sum() == 0 or len(set(y[tr & ~ie])) < 2:
                continue
            rf = forest(seed).fit(F[tr & ~ie], y[tr & ~ie])
            oof[ie] = rf.predict_proba(F[ie])[:, 1]
        ok_in = tr & ~np.isnan(oof)
        calm_in = (y[ok_in] == 0).sum() * CLIP_SECONDS / 60
        thr, m = tune(np.nan_to_num(oof), y, episode, end_t, onset_t,
                      sorted(set(episode[ok_in])), calm_in)
        # ---- final model on all training footage, scored on the held-out footage ----
        rf = forest(seed).fit(F[tr], y[tr])
        p_all[te] = rf.predict_proba(F[te])[:, 1]
        eps_te = sorted(set(episode[te]))
        r = score_alerts(p_all, y, episode, end_t, onset_t, eps_te, thr, m)
        calm_te = (y[te] == 0).sum() * CLIP_SECONDS / 60
        per_fold.append(dict(held_out=sorted(int(g) for g in held), threshold=thr, run=m,
                             caught=r["caught"], total=r["total"], false=r["false"],
                             calm_minutes=round(calm_te, 2)))
        print(f"  [{title}] fold {k}/{len(outer_folds)}: rule chosen on training data = threshold {thr:.2f}, "
              f"{m} clip(s); held-out caught {r['caught']}/{r['total']}, false alerts {r['false']}", flush=True)
        for key in ("caught", "total", "false"):
            pooled[key] += r[key]
        pooled["delays"] += r["delays"]
        pooled["events"] += r["events"]
        pooled["calm_min"] += calm_te
        for ev in r["events"]:                          # attribute events and false alerts to cameras
            s = int(scene[np.where(episode == ev["episode"])[0][0]])
            d = per_scene.setdefault(s, dict(caught=0, total=0, false=0, calm_min=0.0, delays=[], thr=[]))
            d["caught"] += ev["caught"]
            d["total"] += 1
            if ev["delay_s"] is not None:
                d["delays"].append(ev["delay_s"])
        for s in sorted(set(scene[te])):
            d = per_scene.setdefault(int(s), dict(caught=0, total=0, false=0, calm_min=0.0, delays=[], thr=[]))
            sm = te & (scene == s)
            d["calm_min"] += (y[sm] == 0).sum() * CLIP_SECONDS / 60
            d["thr"].append((thr, m))
            rr = score_alerts(p_all, y, episode, end_t, onset_t, sorted(set(episode[sm])), thr, m)
            d["false"] += rr["false"]
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y, p_all)) if len(set(y)) == 2 else float("nan")
    auc_cam = {int(s): float(roc_auc_score(y[scene == s], p_all[scene == s]))
               for s in sorted(set(scene)) if len(set(y[scene == s])) == 2}
    out = dict(title=title, auc=auc, auc_by_camera=auc_cam, pooled=pooled, per_fold=per_fold,
               per_camera=per_scene, scores=p_all)
    if deployed is not None:                            # the saved rule on the same predictions (optimistic)
        thr_d, m_d = deployed
        r = score_alerts(p_all, y, episode, end_t, onset_t, sorted(set(episode)), thr_d, m_d)
        out["deployed_rule_note"] = dict(threshold=thr_d, run=m_d, caught=r["caught"], total=r["total"],
                                         false=r["false"],
                                         calm_minutes=round((y == 0).sum() * CLIP_SECONDS / 60, 2))
    return out


# ====================================================================== report
def fmt_block(name, d, camnames):
    lines = []
    c, n, fa, mins = d["caught"], d["total"], d["false"], d["calm_min"]
    lo, hi = wilson(c, n)
    flo, fhi = poisson_ci(fa, max(mins, 1e-9))
    dl = d["delays"]
    lines.append(f"{name}: caught {c} of {n} events ({100 * c / max(n, 1):.0f}%, 95% interval {100 * lo:.0f}-{100 * hi:.0f}%); "
                 f"{fa} false alert(s) in {mins:.1f} min of calm footage = {fa / max(mins, 1e-9):.2f} per min "
                 f"(95% interval {flo:.2f}-{fhi:.2f}).")
    if dl:
        lines.append(f"   detection delay after the labelled start: median {np.median(dl):.1f} s, "
                     f"range {min(dl):.1f} to {max(dl):.1f} s (negative = before the labelled start)")
    else:
        lines.append("   detection delay: no event was caught")
    return [" ".join(x.strip() for x in lines)]


def write_report(path_md, path_json, meta, results, fps_info):
    cam = meta["camera_names"]
    L = ["# Evaluation of the panic detector", "",
         f"Mode: **{meta['mode']}**. Clips: {meta['clips']} ({meta['panic_clips']} panic clips), "
         f"{meta['events']} labelled panic events, {meta['cameras']} cameras, "
         f"{meta['calm_minutes']:.1f} minutes of calm footage (one clip = {CLIP_SECONDS:.1f} s).", "",
         "How it was tested: the alert rule (threshold and clips in a row) was chosen only from "
         "out-of-fold predictions on training footage. The held-out footage was never used to choose anything. "
         f"An alert within about {TOL_CLIPS * CLIP_SECONDS:.0f} s of a labelled panic counts as correct; any other alert is a false alert.", ""]
    for r in results:
        L += [f"## {r['title']}", f"AUC (raw scores, held-out predictions): **{r['auc']:.3f}** (0.5 = guessing).", ""]
        L += ["- " + t for t in fmt_block("All held-out footage", r["pooled"], cam)]
        L += ["", "| Camera | Events caught | False alerts | Calm minutes | False alerts per min | AUC |", "|---|---|---|---|---|---|"]
        for s, d in sorted(r["per_camera"].items()):
            L.append(f"| {cam[s]} | {d['caught']} of {d['total']} | {d['false']} | {d['calm_min']:.1f} | "
                     f"{d['false'] / max(d['calm_min'], 1e-9):.2f} | {r['auc_by_camera'].get(s, float('nan')):.3f} |")
        L += ["", "Rule chosen in each fold (from training footage only): " +
              "; ".join(f"held out {f['held_out']} -> threshold {f['threshold']:.2f}, {f['run']} clip(s)" for f in r["per_fold"]), ""]
        if "deployed_rule_note" in r:
            x = r["deployed_rule_note"]
            L += [f"For comparison, the saved rule (threshold {x['threshold']:.2f}, {x['run']} clips) on the same "
                  f"predictions caught {x['caught']} of {x['total']} with {x['false']} false alerts in {x['calm_minutes']} min. "
                  "That rule was chosen on this same footage, so this comparison is optimistic.", ""]
    L += ["## Processing speed", ""]
    L += [f"- {t}" for t in fps_info] + [""]
    L += ["## What these numbers can and cannot show", "",
          "- There is one labelled video: 11 events, 3 cameras, a few minutes of calm footage. A single false alert changes the per-minute rate a lot, which is why the intervals are wide.",
          "- The camera-held-out test trains on only 2 cameras. A good result here would still not show that the detector works on a camera that is not in this video; a poor result is expected.",
          "- Detection delay is measured from the labelled start of the panic. Labels have no 'before the panic' marker, so a true early-warning lead time cannot be measured from this data.",
          "- The zone indicators, trends, early warnings and camera-health checks have no labels at all and are NOT evaluated here.",
          "- To support a stronger claim you need labelled footage from more cameras (ideally the real deployment cameras), with the start and end frame of each panic event and several hours of calm footage.",
          "- The suggested staff actions are fixed rules and are not evaluated."]
    path_md.write_text("\n".join(L), encoding="utf-8")
    ser = []
    for r in results:
        d = {k: v for k, v in r.items() if k not in ("scores",)}
        d["per_camera"] = {cam[s]: v for s, v in r["per_camera"].items()}
        d["auc_by_camera"] = {cam[s]: v for s, v in r["auc_by_camera"].items()}
        d["pooled"] = {k: v for k, v in r["pooled"].items()}
        ser.append(d)
    path_json.write_text(json.dumps(dict(meta=meta, results=ser, processing=fps_info), indent=2, default=float),
                         encoding="utf-8")


def yolo_bench(video, n):
    try:
        import cv2
        from ultralytics import YOLO
    except Exception as e:
        return f"People counter speed: not measured ({type(e).__name__}: {e})"
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return "People counter speed: not measured (no frames)"
    model = YOLO("yolov8n.pt")
    model.predict(frames[0], imgsz=640, conf=0.25, classes=[0], verbose=False)       # warm-up
    t0 = time.time()
    for f in frames:
        model.predict(f, imgsz=640, conf=0.25, classes=[0], verbose=False)
    return f"People counter (YOLOv8n, 640 px): {len(frames) / (time.time() - t0):.1f} frames/s on this PC (the system asks for about 3)."


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use umn_clips.npz (64 px); no video needed")
    ap.add_argument("--video", default=str(HERE / "Crowd-Activity-All.avi"))
    ap.add_argument("--labels", default=str(HERE / "umn_frame_labels.npy"))
    ap.add_argument("--cuts", type=int, nargs="*", default=[1453, 5596], help="frames where the camera changes")
    ap.add_argument("--no-caption-mask", action="store_true", help="the video has no UMN red caption")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--yolo-bench", type=int, default=0, metavar="N")
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()

    lab_path = Path(a.labels)
    if not lab_path.exists():
        sys.exit(f"Missing label file {lab_path}. It is made by umn_labels.py from Crowd-Activity-All.avi. "
                 "Without exact per-frame labels no recall or false-alert rate can be measured.")
    labels = np.load(lab_path).astype(bool)
    plan, runs = build_plan(labels, a.cuts)
    if not plan:
        sys.exit("No clips could be built from these labels.")
    y = np.array([p["y"] for p in plan])
    scene = np.array([p["scene"] for p in plan])
    episode = np.array([p["episode"] for p in plan])
    end_t = np.array([p["frames"][-1] / FPS_VIDEO for p in plan])
    onset_t = np.array([r[0] / FPS_VIDEO for r in runs])
    n_cam = len(a.cuts) + 1
    camnames = SCENE_NAMES if n_cam == 3 else [f"camera {i + 1}" for i in range(n_cam)]
    calm_min = (y == 0).sum() * CLIP_SECONDS / 60
    print(f"{len(plan)} clips, {int(y.sum())} panic clips, {len(runs)} events, {n_cam} cameras, "
          f"{calm_min:.1f} min of calm footage")

    fps_info = []
    if a.quick:
        cache = Path(a.video).with_name("umn_clips.npz")
        if not cache.exists():
            cache = HERE / "umn_clips.npz"
        if not cache.exists():
            sys.exit("umn_clips.npz not found. Run train_umn.py once to build it, or run without --quick.")
        F = features_from_cache(cache, plan)
        mode = "quick (64 px cached flows; NOT the deployed 128 px setup)"
        fps_info.append("Not measured in quick mode (the video is not read). Run without --quick to measure it.")
    else:
        video = Path(a.video)
        if not video.exists():
            sys.exit(f"Video not found: {video}. Put Crowd-Activity-All.avi in this folder, or use --quick.")
        F, secs, nframes = features_from_video(video, plan, not a.no_caption_mask,
                                               HERE / "eval_features_128.npz", a.rebuild)
        mode = f"full ({pc.R} px, same measurement as the deployed detector)"
        fps_info.append(f"Motion pipeline (flow + 11 features) measured {len(plan)} clips from {nframes} sampled frames in "
                        f"{secs:.0f} s = {nframes / max(secs, 1e-9):.0f} sampled frames/s on this PC "
                        f"(the live system needs {pc.TARGET_FPS}). Random forest prediction time is not included; "
                        "it adds a few milliseconds per clip. This was measured when the features were first computed.")
    if a.yolo_bench > 0:
        fps_info.append(yolo_bench(a.video, a.yolo_bench))

    deployed = None
    try:
        import joblib
        d = joblib.load(HERE / "panic_detector.joblib")
        deployed = (float(d["threshold"]), int(d["min_run"]))
    except Exception:
        pass

    eps = sorted(set(episode))
    folds_a = [{e for e in eps if e % EP_FOLDS == f} for f in range(EP_FOLDS)]
    folds_a = [f for f in folds_a if f]
    folds_b = [{s} for s in sorted(set(scene))]
    print("\nA) new events, known cameras ...")
    ra = run_protocol("A: new events, known cameras", F, y, scene, episode, end_t, onset_t, folds_a, episode,
                      a.seed, deployed)
    print("\nB) new camera (whole camera held out) ...")
    rb = run_protocol("B: new camera", F, y, scene, episode, end_t, onset_t, folds_b, scene, a.seed, None)

    meta = dict(mode=mode, clips=len(plan), panic_clips=int(y.sum()), events=len(runs), cameras=n_cam,
                calm_minutes=calm_min, camera_names=camnames, seed=a.seed, clip_seconds=CLIP_SECONDS,
                tolerance_clips=TOL_CLIPS)
    out = Path(a.out)
    write_report(out / "evaluation_report.md", out / "evaluation_results.json", meta, [ra, rb], fps_info)
    print("\n" + (out / "evaluation_report.md").read_text(encoding="utf-8"))
    print(f"\nSaved: {out / 'evaluation_report.md'} and evaluation_results.json")


if __name__ == "__main__":
    main()
