"""
train_model.py  -  Crowd risk classifier (Normal / High_Risk)

Pipeline:
  video or frame folder -> resize + blur -> Farneback optical flow
  -> CNN (per frame) + LSTM (over time) -> softmax

How to run (VS Code terminal, venv active):
  python train_model.py             # first run builds a cache (slow), later runs are fast
  python train_model.py --rebuild   # rebuild the cache after you add / change data

Put this file next to your "dataset" folder:
  CrowdProject/
    train_model.py
    dataset/
      Normal/  High_Risk/
"""
import os
import re
import sys
import json
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import cv2

# ======================= SETTINGS (change here) =======================
DATASET_DIR = Path(__file__).resolve().parent / "dataset"
CLASSES = ["Normal", "High_Risk"]   # folder names = class names

IMG = 64                 # frames are resized to IMG x IMG
T = 10                   # one clip = T optical-flow frames
STEP_VIDEO = 3           # use every 3rd frame of a video (less repeat, more motion)
STEP_FRAMES = 1          # use every frame of a frame-image folder
CLIP_STRIDE = 5          # next clip starts 5 frames later (clips overlap)
MAX_CLIPS_PER_UNIT = 30  # max clips from one video / one frame folder
MAX_SAMPLED_FRAMES = 1500
FLOW_SCALE = 3.0         # flow values are divided by this, then clipped to [-1, 1]

TEST_FRACTION = 0.20     # 20% of SOURCES (not clips) are kept for testing
VAL_FRACTION = 0.15      # of the remaining sources, used for early stopping
EPOCHS = 40
BATCH = 16
SEED = 42

CACHE = Path(__file__).resolve().parent / "clips_cache.npz"
SPLIT_FILE = Path(__file__).resolve().parent / "split.json"
MODEL_OUT = Path(__file__).resolve().parent / "crowd_model.keras"
CM_IMAGE = Path(__file__).resolve().parent / "confusion_matrix.png"
# ======================================================================

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".flv", ".webm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg"}
SKIP_DIRS = {"image", "images", "json"}   # e.g. Crowd-UIT/Image and /Json are not used


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# --------------------------- preprocessing ---------------------------
def prep(frame):
    """resize + grayscale + blur (uint8)"""
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame = cv2.resize(frame, (IMG, IMG))
    return cv2.GaussianBlur(frame, (3, 3), 0)


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames, i = [], 0
    while len(frames) < MAX_SAMPLED_FRAMES:
        if not cap.grab():
            break
        if i % STEP_VIDEO == 0:
            ok, f = cap.retrieve()
            if ok:
                frames.append(prep(f))
        i += 1
    cap.release()
    return frames


def read_frame_folder(files):
    files = sorted(files, key=lambda p: natural_key(p.name))[::STEP_FRAMES]
    frames = []
    for p in files[:MAX_SAMPLED_FRAMES]:
        f = cv2.imread(str(p))
        if f is not None:
            frames.append(prep(f))
    return frames


def flow_clip(frames):
    """T+1 gray frames -> (T, IMG, IMG, 3) array: [flow_x, flow_y, magnitude]"""
    out = []
    for a, b in zip(frames[:-1], frames[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
        out.append(np.dstack([
            np.clip(fl[..., 0] / FLOW_SCALE, -1, 1),
            np.clip(fl[..., 1] / FLOW_SCALE, -1, 1),
            np.clip(mag / FLOW_SCALE, 0, 1),
        ]))
    return np.asarray(out, dtype=np.float16)


def make_clips(frames):
    n = len(frames)
    if n < T + 1:
        return []
    starts = list(range(0, n - T, CLIP_STRIDE))
    if len(starts) > MAX_CLIPS_PER_UNIT:
        idx = np.linspace(0, len(starts) - 1, MAX_CLIPS_PER_UNIT).astype(int)
        starts = [starts[i] for i in idx]
    return [flow_clip(frames[s:s + T + 1]) for s in starts]


# --------------------------- find the data ---------------------------
def find_units():
    """A unit = one video file OR one folder of frame images.
    group = the 'source' used for splitting, so the same source never lands
    in both train and test."""
    units = []
    for ci, cname in enumerate(CLASSES):
        root = DATASET_DIR / cname
        if not root.exists():
            print(f"WARNING: folder not found: {root}")
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS]
            d = Path(dirpath)
            rel = d.relative_to(DATASET_DIR).parts
            imgs = [d / f for f in filenames if Path(f).suffix.lower() in IMAGE_EXT]
            if imgs:
                # frames: group = Class/Dataset/Event  (e.g. High_Risk/.../1_Times_Square)
                units.append((ci, "/".join(rel[:3]), "frames", imgs, "/".join(rel)))
            for f in filenames:
                if Path(f).suffix.lower() in VIDEO_EXT:
                    label = "/".join(rel + (f,))
                    units.append((ci, label, "video", d / f, label))
    return units


def build_cache():
    units = find_units()
    if not units:
        sys.exit(f"No videos or frames found under {DATASET_DIR}")
    X, y, g = [], [], []
    for k, (ci, group, kind, payload, label) in enumerate(units, 1):
        frames = read_video(payload) if kind == "video" else read_frame_folder(payload)
        clips = make_clips(frames)
        print(f"[{k}/{len(units)}] {CLASSES[ci]:9s} {len(clips):3d} clips  <- {label}")
        for c in clips:
            X.append(c)
            y.append(ci)
            g.append(group)
    if not X:
        sys.exit("No clips could be built. Check that your videos open with OpenCV.")
    X = np.asarray(X, dtype=np.float16)
    np.savez_compressed(CACHE, X=X, y=np.asarray(y), g=np.asarray(g))
    print(f"Saved cache: {CACHE.name}  ({len(X)} clips)")


# ------------------------- video-level split -------------------------
def split_groups(y, g):
    rng = random.Random(SEED)
    train, val, test = set(), set(), set()
    print("\nSources (groups) per class:")
    for ci, cname in enumerate(CLASSES):
        groups = sorted(set(g[y == ci]))
        print(f"  {cname:9s}: {len(groups)} sources, {int((y == ci).sum())} clips")
        if len(groups) < 3:
            sys.exit(f"Class '{cname}' has only {len(groups)} source(s). Need at least 3 "
                     f"so train / validation / test each get one. Add more videos.")
        if len(groups) < 6:
            print(f"  WARNING: only {len(groups)} sources for {cname}, "
                  f"test accuracy will be shaky. More sources = more trustworthy result.")
        rng.shuffle(groups)
        n_test = max(1, round(TEST_FRACTION * len(groups)))
        rest = groups[n_test:]
        n_val = max(1, round(VAL_FRACTION * len(rest)))
        test |= set(groups[:n_test])
        val |= set(rest[:n_val])
        train |= set(rest[n_val:])
    return train, val, test


# ------------------------------ model ------------------------------
def build_model():
    from tensorflow.keras import layers, models

    inp = layers.Input(shape=(T, IMG, IMG, 3))
    x = layers.TimeDistributed(layers.Conv2D(16, 3, activation="relu", padding="same"))(inp)
    x = layers.TimeDistributed(layers.MaxPooling2D(2))(x)
    x = layers.TimeDistributed(layers.Conv2D(32, 3, activation="relu", padding="same"))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D(2))(x)
    x = layers.TimeDistributed(layers.Conv2D(64, 3, activation="relu", padding="same"))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D(2))(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)  # fewer weights than Flatten = less overfitting
    x = layers.Dropout(0.4)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    model = models.Model(inp, out)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def make_dataset(X, y, shuffle):
    import tensorflow as tf
    eye = np.eye(len(CLASSES), dtype="float32")

    def gen():
        idx = np.arange(len(X))
        if shuffle:
            np.random.shuffle(idx)
        for i in idx:
            yield X[i].astype("float32"), eye[y[i]]

    sig = (tf.TensorSpec((T, IMG, IMG, 3), tf.float32),
           tf.TensorSpec((len(CLASSES),), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).batch(BATCH).prefetch(1)


# ------------------------------ main ------------------------------
def main():
    if "--rebuild" in sys.argv or not CACHE.exists():
        build_cache()
    data = np.load(CACHE)
    X, y, g = data["X"], data["y"], data["g"]
    print(f"\nLoaded {len(X)} clips, shape per clip = {X.shape[1:]}")

    train_g, val_g, test_g = split_groups(y, g)
    tr = np.isin(g, list(train_g))
    va = np.isin(g, list(val_g))
    te = np.isin(g, list(test_g))
    print(f"\nclips -> train {tr.sum()} | val {va.sum()} | test {te.sum()}")
    SPLIT_FILE.write_text(json.dumps(
        {"train": sorted(train_g), "val": sorted(val_g), "test": sorted(test_g)}, indent=2))
    print(f"Saved which sources are in test: {SPLIT_FILE.name}")

    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
    tf.keras.utils.set_random_seed(SEED)

    present = np.unique(y[tr])
    cw = compute_class_weight("balanced", classes=present, y=y[tr])
    class_weight = {int(c): float(w) for c, w in zip(present, cw)}
    print("class weights:", class_weight)

    model = build_model()
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=3, verbose=1),
    ]
    model.fit(make_dataset(X[tr], y[tr], True),
              validation_data=make_dataset(X[va], y[va], False),
              epochs=EPOCHS, class_weight=class_weight, callbacks=callbacks)
    model.save(MODEL_OUT)
    print(f"Saved model: {MODEL_OUT.name}")

    # ---------- evaluation on sources the model has NEVER seen ----------
    Xte, yte, gte = X[te], y[te], g[te]
    prob = model.predict(make_dataset(Xte, yte, False), verbose=0)
    pred = prob.argmax(1)
    labels = list(range(len(CLASSES)))

    print("\n=========== TEST RESULTS (unseen sources) ===========")
    print(f"Clip-level accuracy: {accuracy_score(yte, pred) * 100:.1f}%")
    cm = confusion_matrix(yte, pred, labels=labels)
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(f"{'':10s}" + "".join(f"{c:>11s}" for c in CLASSES))
    for i, row in enumerate(cm):
        print(f"{CLASSES[i]:10s}" + "".join(f"{v:11d}" for v in row))
    print("\n", classification_report(yte, pred, labels=labels, target_names=CLASSES,
                                       zero_division=0))

    print("Video-level result (majority vote of clips from each test source):")
    correct = 0
    srcs = sorted(set(gte))
    for s in srcs:
        m = gte == s
        true_c = int(np.bincount(yte[m]).argmax())
        pred_c = int(np.bincount(pred[m], minlength=len(CLASSES)).argmax())
        correct += true_c == pred_c
        print(f"  {'OK ' if true_c == pred_c else 'BAD'} true={CLASSES[true_c]:9s} "
              f"pred={CLASSES[pred_c]:9s} {s}")
    print(f"Video-level accuracy: {correct}/{len(srcs)} = {correct / len(srcs) * 100:.1f}%")

    # confusion-matrix picture
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels)
    ax.set_xticklabels(CLASSES)
    ax.set_yticks(labels)
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (unseen sources)")
    for i in labels:
        for j in labels:
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(CM_IMAGE, dpi=150)
    print(f"Saved picture: {CM_IMAGE.name}")


if __name__ == "__main__":
    main()
