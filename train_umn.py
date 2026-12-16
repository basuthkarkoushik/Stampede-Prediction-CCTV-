"""
train_umn.py - panic detection on the UMN video, with EXACT labels

Uses umn_frame_labels.npy (made by umn_labels.py). The red caption is blacked out
before anything is computed, so the model cannot read it.

Two honest tests, both on parts of the video the model never trained on:
  A) EPISODES: hold out whole panic events (same camera was seen in training).
     This is the realistic case for a fixed CCTV camera.
  B) SCENES:   hold out a whole camera (lawn / hall / plaza). The hard case.

For each test it also runs a simple baseline (random forest on motion numbers).

Run:  python train_umn.py             # builds the clips on the first run
      python train_umn.py --rebuild
(Test A takes ~25 min, then test B ~15 min. You can stop after the first report
 with Ctrl+C.)
"""
import sys
from pathlib import Path

import numpy as np
import cv2

import train_model as tm
from train_model import IMG, T, BATCH, EPOCHS, SEED
from train_cv import make_ds, motion_features

assert len(tm.CLASSES) == 2, "train_model.py must have CLASSES = ['Normal', 'High_Risk']"

HERE = Path(__file__).resolve().parent
VIDEO = HERE / "Crowd-Activity-All.avi"
LABELS = HERE / "umn_frame_labels.npy"
CACHE = HERE / "umn_clips.npz"

SCENE_CUTS = [1453, 5596]        # found by umn_peek.py: lawn | hall | plaza
CAPTION = (0, 50, 0, 220)        # rows y0..y1, columns x0..x1 of the red caption
STEP = 3                         # use every 3rd frame (10 fps)
STRIDE = 3                       # next clip starts 3 sampled frames later
EP_FOLDS = 6                     # test A: 6 folds, each holds out ~2 events
SCENE_NAMES = ["lawn", "hall", "plaza"]


def scene_of(f):
    return int(f >= SCENE_CUTS[0]) + int(f >= SCENE_CUTS[1])


# ----------------------------- build clips -----------------------------
def build():
    labels = np.load(LABELS)
    n = len(labels)
    cap = cv2.VideoCapture(str(VIDEO))
    gray = []
    y0, y1, x0, x1 = CAPTION
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f[y0:y1, x0:x1] = 128                 # black out the caption
        gray.append(tm.prep(f))
    cap.release()
    if len(gray) != n:
        sys.exit(f"Video has {len(gray)} frames but labels have {n}. Run umn_labels.py again.")

    # abnormal segments -> episodes (calm run-up + panic), never crossing a camera cut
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
    X, y, scene, episode = [], [], [], []
    for k, (a, b) in enumerate(runs):
        s = scene_of(a)
        same_prev = k > 0 and scene_of(runs[k - 1][0]) == s
        ep_start = runs[k - 1][1] + 1 if same_prev else scene_start[s]
        same_next = k + 1 < len(runs) and scene_of(runs[k + 1][0]) == s
        ep_end = b if same_next else scene_end[s]
        idx = np.arange(ep_start, ep_end + 1, STEP)
        for w in range(0, len(idx) - T, STRIDE):
            fr = idx[w:w + T + 1]
            X.append(tm_flow(gray, fr))
            y.append(int(labels[fr[0]:fr[-1] + 1].mean() >= 0.5))
            scene.append(s)
            episode.append(k)
        print(f"episode {k:2d} (scene {SCENE_NAMES[s]:5s}): frames {ep_start}-{ep_end}, "
              f"panic {a}-{b}  -> {sum(1 for e in episode if e == k)} clips")
    X = np.asarray(X, dtype=np.float16)
    np.savez_compressed(CACHE, X=X, y=np.asarray(y), scene=np.asarray(scene),
                        episode=np.asarray(episode))
    print(f"Saved {CACHE.name}: {len(X)} clips, {int(np.sum(y))} abnormal")


def tm_flow(gray, fr):
    return tm.flow_clip([gray[j] for j in fr])


# ----------------------------- model -----------------------------
def train_predict(Xtr, ytr, Xva, yva, Xte):
    """Train the CNN+LSTM, return the probability of 'abnormal' for the test clips."""
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    present = np.unique(ytr)
    cw = compute_class_weight("balanced", classes=present, y=ytr)
    class_weight = {int(c): float(w) for c, w in zip(present, cw)}
    model = tm.build_model()
    steps = int(np.ceil(len(Xtr) / BATCH))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]
    hist = model.fit(make_ds(Xtr, ytr, True, True, repeat=True), steps_per_epoch=steps,
                     validation_data=make_ds(Xva, yva, False, False),
                     epochs=EPOCHS, class_weight=class_weight, callbacks=callbacks, verbose=0)
    prob = model.predict(make_ds(Xte, np.zeros(len(Xte), dtype=int), False, False), verbose=0)
    return prob[:, 1], len(hist.history["loss"])


def rf_predict(Ftr, ytr, Fte):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                random_state=SEED, n_jobs=-1)
    rf.fit(Ftr, ytr)
    return rf.predict_proba(Fte)[:, 1]


# ----------------------------- protocols -----------------------------
def run_protocol(name, X, y, feats, groups, folds, val_of):
    """groups: group id per clip. folds: list of sets of group ids to hold out.
    val_of(fold_index, test_groups) -> set of group ids used for early stopping."""
    p_cnn = np.full(len(y), np.nan)
    p_rf = np.full(len(y), np.nan)
    for k, test_g in enumerate(folds, 1):
        te = np.isin(groups, list(test_g))
        va = np.isin(groups, list(val_of(k - 1, test_g)))
        tr = ~te & ~va
        print(f"[{name}] fold {k}/{len(folds)}: train {tr.sum()} | val {va.sum()} | test {te.sum()} clips "
              f"(abnormal in test: {int(y[te].sum())}) ...", flush=True)
        p_rf[te] = rf_predict(feats[~te], y[~te], feats[te])
        p_cnn[te], ep = train_predict(X[tr], y[tr], X[va], y[va], X[te])
        print(f"      trained {ep} epochs", flush=True)
    return p_cnn, p_rf


def report(title, y, prob, groups, group_label):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
    pred = (prob >= 0.5).astype(int)
    print(f"\n==================== {title} ====================")
    print(f"AUC (1.0 = perfect, 0.5 = guessing): {roc_auc_score(y, prob):.3f}")
    print(f"Balanced accuracy at 0.5:            {balanced_accuracy_score(y, pred) * 100:.1f}%   (guessing = 50%)")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print("Confusion matrix (rows = true, columns = predicted):")
    print(f"{'':10s}{'Normal':>10s}{'Abnormal':>10s}")
    print(f"{'Normal':10s}{cm[0, 0]:10d}{cm[0, 1]:10d}")
    print(f"{'Abnormal':10s}{cm[1, 0]:10d}{cm[1, 1]:10d}")
    print(f"\nPer {group_label}: abnormal clips caught / false alarms on normal clips")
    for g in sorted(set(groups)):
        m = groups == g
        a, nrm = (m & (y == 1)), (m & (y == 0))
        caught = int((pred[a] == 1).sum())
        false_alarm = int((pred[nrm] == 1).sum())
        print(f"   {group_label} {g}: caught {caught}/{int(a.sum())}   false alarms {false_alarm}/{int(nrm.sum())}")


def main():
    if "--rebuild" in sys.argv or not CACHE.exists():
        build()
    d = np.load(CACHE)
    X, y, scene, episode = d["X"], d["y"], d["scene"], d["episode"]
    print(f"\nLoaded {len(X)} clips: {int((y == 0).sum())} normal, {int((y == 1).sum())} abnormal, "
          f"{len(set(episode))} episodes, {len(set(scene))} scenes")
    feats = motion_features(X)

    # ---- A) hold out whole panic events (same cameras seen in training) ----
    eps = sorted(set(episode))
    folds = [set(e for e in eps if e % EP_FOLDS == f) for f in range(EP_FOLDS)]
    val_a = lambda i, tg: {e for e in eps if e % EP_FOLDS == (i + 1) % EP_FOLDS}
    p_cnn, p_rf = run_protocol("A events", X, y, feats, episode, folds, val_a)
    report("A) NEW EVENTS, known cameras - CNN + LSTM", y, p_cnn, episode, "event")
    report("A) NEW EVENTS, known cameras - BASELINE random forest", y, p_rf, episode, "event")

    # ---- B) hold out a whole camera (new viewpoint, never seen) ----
    p_cnn_b = np.full(len(y), np.nan)
    p_rf_b = np.full(len(y), np.nan)
    for k, s in enumerate(sorted(set(scene)), 1):
        te = scene == s
        vs = (s + 1) % 3
        va = episode == min(e for e in eps if scene[episode == e][0] == vs)
        tr = ~te & ~va
        print(f"[B cameras] fold {k}/3: test camera = {SCENE_NAMES[s]} | train {tr.sum()} | val {va.sum()} "
              f"| test {te.sum()} clips ...", flush=True)
        p_rf_b[te] = rf_predict(feats[~te], y[~te], feats[te])
        p_cnn_b[te], ep = train_predict(X[tr], y[tr], X[va], y[va], X[te])
        print(f"      trained {ep} epochs", flush=True)
    sc_names = np.array([SCENE_NAMES[s] for s in scene])
    report("B) NEW CAMERA - CNN + LSTM", y, p_cnn_b, sc_names, "camera")
    report("B) NEW CAMERA - BASELINE random forest", y, p_rf_b, sc_names, "camera")


if __name__ == "__main__":
    main()
