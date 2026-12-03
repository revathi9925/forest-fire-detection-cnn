"""Train and evaluate a CNN that classifies images as fire / no_fire.

Usage:
    python train.py --data-dir data --epochs 15
Outputs (in models/):
    fire_cnn.keras, metrics.json, confusion_matrix.png, training_curves.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

IMG_SIZE = (128, 128)
CLASSES = ["no_fire", "fire"]  # label 0 = no_fire, label 1 = fire
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
AUTOTUNE = tf.data.AUTOTUNE


def is_readable(path):
    """True only if the file is non-empty and TensorFlow can decode it."""
    try:
        if Path(path).stat().st_size == 0:
            return False
        tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        return True
    except Exception:
        return False


def collect_files(data_dir):
    paths, labels, skipped = [], [], []
    for label, cls in enumerate(CLASSES):
        folder = Path(data_dir) / cls
        if not folder.is_dir():
            raise SystemExit(f"Missing folder: {folder}. See data/README.md")
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in EXTS:
                if is_readable(str(p)):
                    paths.append(str(p))
                    labels.append(label)
                else:
                    skipped.append(str(p))
    if skipped:
        print(f"WARNING: skipped {len(skipped)} empty/corrupted image(s), e.g.:")
        for p in skipped[:10]:
            print("   ", p)
    if len(set(labels)) < 2:
        raise SystemExit("Need images in both data/fire and data/no_fire.")
    return np.array(paths), np.array(labels)


def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    return img, tf.cast(label, tf.float32)


def make_dataset(paths, labels, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=42)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def build_model():
    return models.Sequential([
        layers.Input(shape=IMG_SIZE + (3,)),
        layers.Rescaling(1.0 / 255),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])


def save_plots(history, cm, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="validation")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="validation")
    axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "training_curves.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES); ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (test set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    out_dir = Path("models"); out_dir.mkdir(exist_ok=True)

    paths, labels = collect_files(args.data_dir)
    print(f"Found {len(paths)} images "
          f"({int(labels.sum())} fire, {int((1 - labels).sum())} no_fire)")

    # 70% train / 15% validation / 15% test, stratified so class balance is preserved
    p_trainval, p_test, y_trainval, y_test = train_test_split(
        paths, labels, test_size=0.15, stratify=labels, random_state=args.seed)
    p_train, p_val, y_train, y_val = train_test_split(
        p_trainval, y_trainval, test_size=0.15 / 0.85, stratify=y_trainval, random_state=args.seed)

    train_ds = make_dataset(p_train, y_train, args.batch_size, training=True)
    val_ds = make_dataset(p_val, y_val, args.batch_size, training=False)
    test_ds = make_dataset(p_test, y_test, args.batch_size, training=False)

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weight,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True)])

    # Evaluate on the held-out test set (never seen during training)
    probs = model.predict(test_ds).ravel()
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    metrics = {
        "num_images": int(len(paths)),
        "train_size": int(len(p_train)), "val_size": int(len(p_val)), "test_size": int(len(p_test)),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }
    print(json.dumps(metrics, indent=2))

    model.save(out_dir / "fire_cnn.keras")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_plots(history, cm, out_dir)
    print("Saved model, metrics.json and plots to models/")


if __name__ == "__main__":
    main()