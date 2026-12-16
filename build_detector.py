"""
build_detector.py - train the final panic detector on the UMN video and choose the alert rule

1. Measures motion (128x128 frames) for every UMN clip.
2. Tests it honestly: every panic event is predicted by a model that never saw it.
3. From those honest predictions it shows what happens at different alert rules
   (threshold x clips-in-a-row: panic events caught vs false alerts per minute of calm video)
   and picks one.
4. Trains the final model on all the data and saves it as panic_detector.joblib.

Run:  python build_detector.py        (takes about 5-10 minutes)
"""
from pathlib import Path
import numpy as np
import cv2
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import panic_core as pc
from umn_resolution import clip_plan
from train_umn import VIDEO, LABELS

HERE = Path(__file__).resolve().parent
OUT = HERE / "panic_detector.joblib"
RUN_OPTIONS = (1, 2, 3)  # alert = this many clips in a row above the threshold
TOL_CLIPS = 7           # an alert within ~2 s (7 clips) of a real panic counts as correct
EP_FOLDS = 6
SEED = 42
CLIP_SECONDS = pc.STRIDE * 3 / 30.0    # a new clip every 0.3 s (UMN is 30 fps, every 3rd frame)
MAX_FALSE_PER_MIN = 0.5                 # target: at most one false alert every 2 minutes


def read_frames():
    cap = cv2.VideoCapture(str(VIDEO))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(pc.prep(f, mask_caption=True))
    cap.release()
    return out


def alert_starts(scores, thr, m):
    starts, run = [], 0
    for i, s in enumerate(scores):
        run = run + 1 if s >= thr else 0
        if run == m:
            starts.append(i)
    return starts


def evaluate(p, y, episode, thr, m):
    """events caught, total events, number of false alerts"""
    caught, false_alerts = 0, 0
    eps = sorted(set(episode))
    for e in eps:
        idx = np.where(episode == e)[0]
        sc, lab = p[idx], y[idx]
        hit = False
        for i in alert_starts(sc, thr, m):
            lo, hi = max(0, i - m + 1 - TOL_CLIPS), i + TOL_CLIPS
            if lab[lo:hi + 1].any():
                hit = True
            else:
                false_alerts += 1
        caught += hit
    return caught, len(eps), false_alerts


def main():
    labels = np.load(LABELS)
    plan = clip_plan(labels)
    y = np.array([p[1] for p in plan])
    scene = np.array([p[2] for p in plan])
    episode = np.array([p[3] for p in plan])

    print("reading video ...", flush=True)
    gray = read_frames()
    print(f"measuring motion for {len(plan)} clips ...", flush=True)
    F = np.array([pc.clip_features([pc.flow(gray[a], gray[b]) for a, b in zip(fr[:-1], fr[1:])])
                  for fr, *_ in plan])

    print("honest test: every event predicted by a model that never saw it ...", flush=True)
    eps = sorted(set(episode))
    oof = np.full(len(y), np.nan)
    for f in range(EP_FOLDS):
        te = np.isin(episode, [e for e in eps if e % EP_FOLDS == f])
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
        rf.fit(F[~te], y[~te])
        oof[te] = rf.predict_proba(F[te])[:, 1]
    print(f"AUC on unseen events: {roc_auc_score(y, oof):.3f}")

    calm_minutes = (y == 0).sum() * CLIP_SECONDS / 60
    print(f"\nCalm video in the test: {calm_minutes:.1f} minutes. "
          f"An alert within ~2 s of a real panic counts as correct.")
    print("Each cell: panic events caught (of 11) / false alerts per minute of calm video\n")
    print(f"{'threshold':>10s} | " + " | ".join(f"{'alert after ' + str(m) + ' clip' + ('s' if m > 1 else ''):^17s}"
                                                 for m in RUN_OPTIONS))
    rows = []
    for thr in np.arange(0.30, 0.951, 0.05):
        cells = []
        for m in RUN_OPTIONS:
            c, n, fa = evaluate(oof, y, episode, thr, m)
            rows.append((float(thr), m, c, n, fa, fa / calm_minutes))
            cells.append(f"{c:3d}/{n} {fa / calm_minutes:6.2f}/min")
        print(f"{thr:10.2f} | " + " | ".join(f"{c:^17s}" for c in cells))

    ok = [r for r in rows if r[5] <= MAX_FALSE_PER_MIN]
    if ok:
        best = max(ok, key=lambda r: (r[2], r[1], r[0]))
    else:
        best = min(rows, key=lambda r: (r[5], -r[2]))
        print(f"\n(No setting reaches {MAX_FALSE_PER_MIN} false alerts per minute; "
              f"taking the one with the fewest.)")
    thr, m, caught, n, fa, per_min = best
    print(f"\nCHOSEN: threshold {thr:.2f}, alert after {m} clip(s) in a row -> catches {caught} of {n} "
          f"panic events, {per_min:.2f} false alerts per minute of calm video")
    print("(Chosen on these same test predictions, so the numbers are a little optimistic.)")

    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced",
                                random_state=SEED, n_jobs=-1)
    rf.fit(F, y)
    joblib.dump({"model": rf, "threshold": thr, "min_run": m}, OUT)
    print(f"\nSaved final detector: {OUT.name}")


if __name__ == "__main__":
    main()