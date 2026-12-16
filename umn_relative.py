"""
umn_relative.py - does "compare with this camera's own calm" fix the new-camera problem?

Idea: a panic is not "a lot of motion", it is "much more motion than this camera
normally shows". So for every clip we divide its motion numbers by the camera's own
calm level, measured from the first ~14 seconds of each episode (the start of every
UMN episode is calm). In a real system this is a short calibration period after the
camera is switched on.

Compares, with the same random-forest model and the same tests as train_umn.py:
  absolute features (what we used so far)   vs   relative features (compared to calm)

Quick: takes about a minute, no deep-learning training.
Run:  python umn_relative.py
"""
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from train_cv import motion_features

HERE = Path(__file__).resolve().parent
K = 15            # first 15 clips of each episode (~14 s) = calibration period
EP_FOLDS = 6
EPS = 0.01
SEED = 42
SCENE_NAMES = ["lawn", "hall", "plaza"]

d = np.load(HERE / "umn_clips.npz")
X, y, scene, episode = d["X"], d["y"], d["scene"], d["episode"]
F = motion_features(X)

pos = np.zeros(len(y), int)
base = np.zeros_like(F)
for e in sorted(set(episode)):
    idx = np.where(episode == e)[0]                # clips are stored in time order
    pos[idx] = np.arange(len(idx))
    base[idx] = np.median(F[idx[:K]], axis=0)
R = np.log((F + EPS) / (base + EPS))               # "how many times above this camera's calm"

evalmask = pos >= K                                 # judge only clips after the calibration period
print(f"{len(y)} clips; judged on {int(evalmask.sum())} clips after calibration "
      f"({int(y[evalmask].sum())} abnormal)\n")


def rf_oof(feat, folds):
    p = np.full(len(y), np.nan)
    for test_ids in folds:
        te = np.isin(groups, list(test_ids))
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
        rf.fit(feat[~te], y[~te])
        p[te] = rf.predict_proba(feat[te])[:, 1]
    return p


def summarize(name, p):
    m = evalmask
    auc = roc_auc_score(y[m], p[m])
    bal = balanced_accuracy_score(y[m], (p[m] >= 0.5).astype(int)) * 100
    print(f"   {name:22s} AUC {auc:.3f}   balanced accuracy {bal:5.1f}%")


# A) hold out whole events
groups = episode
eps = sorted(set(episode))
folds_a = [{e for e in eps if e % EP_FOLDS == f} for f in range(EP_FOLDS)]
print("A) NEW EVENTS, known cameras")
pa_abs = rf_oof(F, folds_a)
pa_rel = rf_oof(R, folds_a)
summarize("absolute features", pa_abs)
summarize("relative to camera calm", pa_rel)

# B) hold out a whole camera
groups = scene
folds_b = [{s} for s in sorted(set(scene))]
print("\nB) NEW CAMERA (never seen)")
pb_abs = rf_oof(F, folds_b)
pb_rel = rf_oof(R, folds_b)
summarize("absolute features", pb_abs)
summarize("relative to camera calm", pb_rel)

print("\nB) per camera, relative features (threshold 0.5): abnormal clips caught / false alarms")
pred = (pb_rel >= 0.5).astype(int)
for s in sorted(set(scene)):
    m = evalmask & (scene == s)
    a, nrm = m & (y == 1), m & (y == 0)
    print(f"   {SCENE_NAMES[s]:6s}: caught {int((pred[a] == 1).sum())}/{int(a.sum())}   "
          f"false alarms {int((pred[nrm] == 1).sum())}/{int(nrm.sum())}   "
          f"AUC {roc_auc_score(y[m], pb_rel[m]):.3f}" if len(set(y[m])) == 2 else f"   {SCENE_NAMES[s]}: n/a")
