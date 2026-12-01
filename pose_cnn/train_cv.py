"""Paired stratified CV for the original LSTM and a separate temporal CNN.

Both models use identical outer folds and fold-specific normalization. Gaussian
landmark noise is applied to training subsets only; validation and test data stay clean.
"""
from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from data import load_pose_sequences
from model import build_model as build_cnn


def build_lstm(input_shape, num_classes):
    """Recreate the original notebook's 64-128-64 stacked LSTM architecture."""
    inputs = tf.keras.Input(shape=input_shape, name="landmark_sequence")
    x = tf.keras.layers.LSTM(64, return_sequences=True, activation="relu")(inputs)
    x = tf.keras.layers.LSTM(128, return_sequences=True, activation="relu")(x)
    x = tf.keras.layers.LSTM(64, return_sequences=False, activation="relu")(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="original_stacked_lstm")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def standardize(train_x, other_x):
    flat = train_x.reshape(-1, train_x.shape[-1])
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return ((train_x-mean[None,:,:])/std[None,:,:]).astype(np.float32), ((other_x-mean[None,:,:])/std[None,:,:]).astype(np.float32), mean, std


def add_training_noise(x, noise_std, seed):
    if noise_std <= 0:
        return x
    rng = np.random.default_rng(seed)
    return (x + rng.normal(0, noise_std, x.shape)).astype(np.float32)


def callbacks(patience):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]


def evaluate_cv(name, builder, x, y, splits, args):
    oof = np.full(len(y), -1, dtype=np.int64)
    fold_rows = []
    for fold, (outer_train, outer_test) in enumerate(splits, start=1):
        inner_train, inner_val = train_test_split(
            outer_train, test_size=0.20, random_state=args.seed+fold, stratify=y[outer_train]
        )
        x_train, x_val = standardize(x[inner_train], x[inner_val])
        # Apply the same training-only augmentation policy to each model.
        x_train = add_training_noise(x_train, args.noise_std, args.seed+fold)
        x_test = ((x[outer_test] - x[inner_train].reshape(-1, x.shape[-1]).mean(axis=0)[None,None,:]) /
                  np.maximum(x[inner_train].reshape(-1, x.shape[-1]).std(axis=0), 1e-6)[None,None,:]).astype(np.float32)
        # Recompute test normalization using exactly the same training statistics.
        flat = x[inner_train].reshape(-1, x.shape[-1])
        mean, std = flat.mean(axis=0, keepdims=True), flat.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        x_test = ((x[outer_test]-mean[None,:,:])/std[None,:,:]).astype(np.float32)

        tf.keras.backend.clear_session()
        seed_everything(args.seed+fold)
        model = builder(x.shape[1:], int(y.max()+1))
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        history = model.fit(x_train, y[inner_train], validation_data=(x_val, y[inner_val]),
                            epochs=args.epochs, batch_size=args.batch_size,
                            callbacks=callbacks(args.patience), verbose=0)
        pred = model.predict(x_test, batch_size=args.batch_size, verbose=0).argmax(axis=1)
        oof[outer_test] = pred
        acc = float(accuracy_score(y[outer_test], pred))
        fold_rows.append({"fold": fold, "train_sequences": int(len(inner_train)),
                          "validation_sequences": int(len(inner_val)),
                          "held_out_sequences": int(len(outer_test)), "best_epoch": int(np.argmin(history.history["val_loss"])+1),
                          "held_out_accuracy": acc})
        print(f"{name} fold {fold}/{len(splits)}: accuracy={acc:.4f}")
    if (oof < 0).any():
        raise RuntimeError(f"{name}: missing out-of-fold predictions")
    p, r, f, _ = precision_recall_fscore_support(y, oof, average="macro", zero_division=0)
    accs = [z["held_out_accuracy"] for z in fold_rows]
    return {
        "model": name, "out_of_fold_accuracy": float(accuracy_score(y, oof)),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
        "fold_accuracy_mean": float(np.mean(accs)), "fold_accuracy_std": float(np.std(accs, ddof=1)),
        "confusion_matrix": confusion_matrix(y, oof, labels=list(range(int(y.max()+1)))).tolist(),
        "classification_report": classification_report(y, oof, output_dict=True, zero_division=0),
        "fold_results": fold_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("MP_Data"))
    ap.add_argument("--output-dir", type=Path, default=Path("pose_cnn/results"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--noise-std", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.folds < 2 or args.noise_std < 0:
        raise ValueError("folds must be >=2 and noise-std must be >=0")
    seed_everything(args.seed)
    x, y, class_names = load_pose_sequences(args.data_dir)
    counts = {n: int((y == i).sum()) for i,n in enumerate(class_names)}
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits = list(splitter.split(x, y))
    print(f"Dataset: {len(x)} sequences; classes={counts}; shape={x.shape[1:]}")
    results = {
        "experiment": "Paired TensorFlow cross-validation: original stacked LSTM and temporal CNN",
        "status": "cross_validation_completed",
        "dataset": {"source":"MP_Data custom-recorded MediaPipe Holistic landmarks",
                    "num_sequences":int(len(x)), "num_classes":len(class_names),
                    "class_names":class_names, "sequences_per_class":counts,
                    "frames_per_sequence":int(x.shape[1]), "features_per_frame":int(x.shape[2])},
        "protocol": {"framework":f"TensorFlow {tf.__version__}", "folds":args.folds,
                     "split":"StratifiedKFold; same outer folds for both architectures",
                     "validation":"20% of each outer training partition, stratified",
                     "normalization":"feature mean/std fitted on inner training subset only",
                     "augmentation":{"type":"Gaussian noise on normalized landmark features",
                                     "std":args.noise_std,
                                     "applied_to":"training subset only; validation and held-out folds unmodified"},
                     "seed":args.seed, "device":"CPU (GitHub Actions runner)"},
        "models": []
    }
    results["models"].append(evaluate_cv("Original stacked LSTM (64-128-64)", build_lstm, x, y, splits, args))
    results["models"].append(evaluate_cv("Separate temporal 1D CNN", build_cnn, x, y, splits, args))
    results["limitations"] = [
        "Only 90 custom-recorded sequences across three gestures.",
        "Sequence-level CV is not performer-independent; unseen-person generalization is untested.",
        "Noise augmentation is training regularization, not a replacement for collecting more varied recordings.",
        "These are not UCF101 results or general-purpose action-recognition benchmarks."
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out=args.output_dir/"metrics.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for m in results["models"]:
        print(f'{m["model"]}: OOF accuracy={m["out_of_fold_accuracy"]:.4f}; macro-F1={m["macro_f1"]:.4f}')
    print(f"Saved paired metrics to {out}")


if __name__ == "__main__":
    main()
