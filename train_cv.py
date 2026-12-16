"""
train_cv.py  -  HONEST evaluation: 5-fold cross-validation BY SOURCE

Every video / frame-folder source is used as test data exactly once, and the
model that predicts it never trained on it. This gives one trustworthy number
instead of a guess from 1-2 test sources.

It also runs a simple baseline (random forest on hand-made motion numbers)
on the same folds, so you can tell if the CNN+LSTM is actually learning
something useful.

Put this file next to train_model.py (it re-uses it) and run:
  python train_cv.py             # uses clips_cache.npz from before
  python train_cv.py --rebuild   # rebuild the cache first (after fixing/adding videos)
"""
import sys
import random
from pathlib import Path

import numpy as np

import train_model as tm
from train_model import CLASSES, T, IMG, BATCH, EPOCHS, SEED

K = 5
OUT_DIR = Path(__file__).resolve().parent
CM_IMAGE = OUT_DIR / "confusion_matrix_cv.png"


# ----------------------------- folds -----------------------------
def make_folds(y, g, k=K):
    """Assign each source to one fold. Sources of every class are spread across folds."""
    rng = random.Random(SEED)
    folds = [set() for _ in range(k)]
    offset = 0
    for ci in range(len(CLASSES)):
        groups = sorted(set(g[y == ci]))
        rng.shuffle(groups)
        for j, gr in enumerate(groups):
            folds[(j + offset) % k].add(gr)
        offset += len(groups)
    return folds


def pick_val_groups(train_groups, y, g):
    """Take ~15% of the training sources of each class for early stopping."""
    rng = random.Random(SEED + 1)
    val = set()
    for ci in range(len(CLASSES)):
        gs = sorted(set(g[(y == ci) & np.isin(g, list(train_groups))]))
        rng.shuffle(gs)
        if len(gs) >= 2:
            val |= set(gs[:max(1, round(0.15 * len(gs)))])
    return val


# ----------------------------- CNN + LSTM -----------------------------
def make_ds(X, y, shuffle, augment, repeat=False):
    import tensorflow as tf
    eye = np.eye(len(CLASSES), dtype="float32")

    def gen():
        idx = np.arange(len(X))
        if shuffle:
            np.random.shuffle(idx)
        for i in idx:
            x = X[i].astype("float32")
            if augment and np.random.rand() < 0.5:      # mirror the clip left-right
                x = x[:, :, ::-1, :].copy()
                x[..., 0] = -x[..., 0]                   # and flip the x-direction of motion
            yield x, eye[y[i]]

    sig = (tf.TensorSpec((T, IMG, IMG, 3), tf.float32),
           tf.TensorSpec((len(CLASSES),), tf.float32))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    if repeat:
        ds = ds.repeat()
    return ds.batch(BATCH).prefetch(1)


def train_fold_cnn(Xtr, ytr, Xva, yva, Xte):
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
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]
    model.fit(make_ds(Xtr, ytr, True, True, repeat=True), steps_per_epoch=steps,
              validation_data=make_ds(Xva, yva, False, False),
              epochs=EPOCHS, class_weight=class_weight, callbacks=callbacks, verbose=2)
    prob = model.predict(make_ds(Xte, np.zeros(len(Xte), dtype=int), False, False), verbose=0)
    return prob.argmax(1)


# ----------------------------- baseline -----------------------------
def motion_features(X):
    """A few simple numbers per clip: how much, how fast, how chaotic the motion is."""
    feats = []
    for c in X:
        c = c.astype("float32")
        dx, dy, mag = c[..., 0], c[..., 1], c[..., 2]
        per_frame = mag.mean(axis=(1, 2))
        ang = np.arctan2(dy, dx)
        hist, _ = np.histogram(ang, bins=8, range=(-np.pi, np.pi), weights=mag)
        p = hist / (hist.sum() + 1e-8)
        entropy = -(p * np.log(p + 1e-8)).sum()          # high = people move in all directions
        feats.append([mag.mean(), mag.std(), per_frame.std(), np.percentile(mag, 95),
                      (mag > 0.3).mean(), (mag > 0.6).mean(),
                      np.abs(dx).mean(), np.abs(dy).mean(),
                      abs(dx.mean()), abs(dy.mean()), entropy])
    return np.asarray(feats, dtype="float32")


# ----------------------------- reporting -----------------------------
def report(name, y, pred, g, save_image=None):
    from sklearn.metrics import (confusion_matrix, classification_report,
                                 accuracy_score, balanced_accuracy_score)
    labels = list(range(len(CLASSES)))
    majority = np.bincount(y).max() / len(y)
    print(f"\n==================== {name} ====================")
    print(f"Clip accuracy:           {accuracy_score(y, pred) * 100:5.1f}%")
    print(f"Balanced accuracy:       {balanced_accuracy_score(y, pred) * 100:5.1f}%   "
          f"(random guessing = {100 / len(CLASSES):.0f}%)")
    print(f"'Always say {CLASSES[int(np.bincount(y).argmax())]}' would get: {majority * 100:5.1f}% clip accuracy")
    cm = confusion_matrix(y, pred, labels=labels)
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(f"{'':10s}" + "".join(f"{c:>11s}" for c in CLASSES))
    for i, row in enumerate(cm):
        print(f"{CLASSES[i]:10s}" + "".join(f"{v:11d}" for v in row))
    print("\n" + classification_report(y, pred, labels=labels, target_names=CLASSES, zero_division=0))

    srcs = sorted(set(g))
    wrong, per_class = [], {c: [0, 0] for c in range(len(CLASSES))}
    for s in srcs:
        m = g == s
        t = int(np.bincount(y[m]).argmax())
        p = int(np.bincount(pred[m], minlength=len(CLASSES)).argmax())
        per_class[t][1] += 1
        per_class[t][0] += t == p
        if t != p:
            wrong.append((CLASSES[t], CLASSES[p], s))
    ok = sum(v[0] for v in per_class.values())
    print(f"Source-level (majority vote per video): {ok}/{len(srcs)} correct = {ok / len(srcs) * 100:.1f}%")
    for c, (a, b) in per_class.items():
        print(f"   {CLASSES[c]:10s}: {a}/{b}")
    if wrong:
        print("   Wrong sources (true -> predicted):")
        for t, p, s in wrong:
            print(f"     {t} -> {p}   {s}")

    if save_image:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(labels); ax.set_xticklabels(CLASSES)
        ax.set_yticks(labels); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{name} ({K}-fold, by source)")
        for i in labels:
            for j in labels:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        fig.savefig(save_image, dpi=150)
        print(f"Saved picture: {Path(save_image).name}")


# ----------------------------- main -----------------------------
def main():
    if "--rebuild" in sys.argv or not tm.CACHE.exists():
        tm.build_cache()
    data = np.load(tm.CACHE)
    X, y, g = data["X"], data["y"], data["g"]
    # one source = one scene/event: keep all files of the same event together
    g = np.array(["/".join(s.split("/")[:3]) for s in g])
    print(f"Loaded {len(X)} clips")
    for ci, c in enumerate(CLASSES):
        print(f"  {c:9s}: {len(set(g[y == ci]))} sources, {int((y == ci).sum())} clips")
        if len(set(g[y == ci])) < K:
            sys.exit(f"Class {c} has fewer than {K} sources. Add more videos first.")

    folds = make_folds(y, g)
    feats = motion_features(X)

    from sklearn.ensemble import RandomForestClassifier
    pred_cnn = np.full(len(y), -1)
    pred_rf = np.full(len(y), -1)

    for k, test_groups in enumerate(folds, 1):
        te = np.isin(g, list(test_groups))
        train_groups = set(g[~te])
        va_groups = pick_val_groups(train_groups, y, g)
        va = np.isin(g, list(va_groups))
        tr = ~te & ~va
        print(f"\n######## Fold {k}/{K}: train {tr.sum()} | val {va.sum()} | test {te.sum()} clips "
              f"({len(test_groups)} test sources) ########")

        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                    class_weight="balanced", random_state=SEED, n_jobs=-1)
        rf.fit(feats[~te], y[~te])
        pred_rf[te] = rf.predict(feats[te])

        pred_cnn[te] = train_fold_cnn(X[tr], y[tr], X[va], y[va], X[te])

    assert (pred_cnn >= 0).all() and (pred_rf >= 0).all()
    report("CNN + LSTM", y, pred_cnn, g, save_image=CM_IMAGE)
    report("BASELINE: random forest on simple motion numbers", y, pred_rf, g)


if __name__ == "__main__":
    main()