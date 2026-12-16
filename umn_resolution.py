"""
umn_resolution.py - does a sharper picture help? (especially the weak "hall" camera)

So far every frame was shrunk to 64x64, which makes the small people in the hall
almost invisible. This repeats the quick random-forest test with 64, 96, 128 and 192
pixel frames (motion measured relative to each camera's own calm, as in umn_relative.py).

No deep-learning training. Takes a few minutes.
Run:  python umn_resolution.py
"""
from pathlib import Path
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from train_cv import motion_features
from train_umn import VIDEO, LABELS, CACHE, SCENE_CUTS, CAPTION, STEP, STRIDE, T, scene_of

RESOLUTIONS = [64, 96, 128, 192]
K = 15               # calibration clips at the start of each episode
EP_FOLDS = 6
EPS = 0.01
SEED = 42
SCENE_NAMES = ["lawn", "hall", "plaza"]
FLOW_SCALE = 3.0


def clip_plan(labels):
    """Same clips as train_umn.py: list of (frame numbers, label, scene, episode)."""
    n = len(labels)
    runs, start = [], None
    for k in range(n + 1):
        on = k < n and labels[k]
        if on and start is None:
            start = k
        if not on and start is not None:
            runs.append((start, k - 1))
            start = None
    scene_start = [0] + SCENE_CUTS
    scene_end = [c - 1 for c in SCENE_CUTS] + [n - 1]
    plan = []
    for k, (a, b) in enumerate(runs):
        s = scene_of(a)
        same_prev = k > 0 and scene_of(runs[k - 1][0]) == s
        ep_start = runs[k - 1][1] + 1 if same_prev else scene_start[s]
        same_next = k + 1 < len(runs) and scene_of(runs[k + 1][0]) == s
        ep_end = b if same_next else scene_end[s]
        idx = np.arange(ep_start, ep_end + 1, STEP)
        for w in range(0, len(idx) - T, STRIDE):
            fr = idx[w:w + T + 1]
            plan.append((fr, int(labels[fr[0]:fr[-1] + 1].mean() >= 0.5), s, k))
    return plan


def read_gray(R):
    cap = cv2.VideoCapture(str(VIDEO))
    y0, y1, x0, x1 = CAPTION
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f[y0:y1, x0:x1] = 128                       # hide the red caption
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        out.append(cv2.GaussianBlur(cv2.resize(g, (R, R)), (3, 3), 0))
    cap.release()
    return out


def clip_features(gray, fr, R):
    flows = []
    for a, b in zip(fr[:-1], fr[1:]):
        fl = cv2.calcOpticalFlowFarneback(gray[a], gray[b], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        fl = fl * (64.0 / R)                         # same units at every resolution
        mag = np.hypot(fl[..., 0], fl[..., 1])
        flows.append(np.dstack([np.clip(fl[..., 0] / FLOW_SCALE, -1, 1),
                                np.clip(fl[..., 1] / FLOW_SCALE, -1, 1),
                                np.clip(mag / FLOW_SCALE, 0, 1)]))
    return motion_features(np.asarray([flows], dtype="float32"))[0]


def oof(feat, y, groups, folds):
    p = np.full(len(y), np.nan)
    for test_ids in folds:
        te = np.isin(groups, list(test_ids))
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
        rf.fit(feat[~te], y[~te])
        p[te] = rf.predict_proba(feat[te])[:, 1]
    return p


def main():
    labels = np.load(LABELS)
    plan = clip_plan(labels)
    y = np.array([p[1] for p in plan])
    scene = np.array([p[2] for p in plan])
    episode = np.array([p[3] for p in plan])
    cached_y = np.load(CACHE)["y"]
    if len(cached_y) != len(y) or not (cached_y == y).all():
        raise SystemExit("Clips do not match umn_clips.npz. Run train_umn.py --rebuild first.")

    pos = np.zeros(len(y), int)
    for e in sorted(set(episode)):
        idx = np.where(episode == e)[0]
        pos[idx] = np.arange(len(idx))
    evalmask = pos >= K
    eps = sorted(set(episode))
    folds_a = [{e for e in eps if e % EP_FOLDS == f} for f in range(EP_FOLDS)]
    folds_b = [{s} for s in sorted(set(scene))]

    print(f"{len(y)} clips ({int(y.sum())} abnormal); judged on {int(evalmask.sum())} after calibration\n")
    rows = []
    for R in RESOLUTIONS:
        print(f"computing motion at {R}x{R} ...", flush=True)
        gray = read_gray(R)
        F = np.array([clip_features(gray, p[0], R) for p in plan])
        base = np.zeros_like(F)
        for e in eps:
            idx = np.where(episode == e)[0]
            base[idx] = np.median(F[idx[:K]], axis=0)
        Rel = np.log((F + EPS) / (base + EPS))
        auc = lambda p, m=evalmask: roc_auc_score(y[m], p[m])
        a_abs = auc(oof(F, y, episode, folds_a))
        a_rel = auc(oof(Rel, y, episode, folds_a))
        pb_abs = oof(F, y, scene, folds_b)
        pb_rel = oof(Rel, y, scene, folds_b)
        per_cam = [roc_auc_score(y[evalmask & (scene == s)], pb_rel[evalmask & (scene == s)])
                   for s in sorted(set(scene))]
        rows.append((R, a_abs, a_rel, auc(pb_abs), auc(pb_rel), per_cam))

    print("\nAUC (1.0 = perfect, 0.5 = guessing). 'rel' = compared with the camera's own calm.")
    print(f"{'size':>6s} | {'NEW EVENTS':^17s} | {'NEW CAMERA':^17s} | new camera, rel, per camera")
    print(f"{'':>6s} | {'abs':>8s} {'rel':>8s} | {'abs':>8s} {'rel':>8s} | "
          + "  ".join(f"{n:>6s}" for n in SCENE_NAMES))
    for R, a1, a2, b1, b2, pc in rows:
        print(f"{R:>4d}px | {a1:8.3f} {a2:8.3f} | {b1:8.3f} {b2:8.3f} | "
              + "  ".join(f"{v:6.3f}" for v in pc))


if __name__ == "__main__":
    main()
